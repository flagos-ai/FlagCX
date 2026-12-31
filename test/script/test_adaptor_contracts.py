"""Host contract tests for SDK adaptors.

SDK stubs deliberately use different enum values from FlagCX. These tests
check API wiring and error propagation; PPU CI checks the actual SDK ABI and
device execution.
"""
import os
import importlib.util
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
CXX = os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++")
INCLUDE = ROOT / "flagcx/adaptor/include"

def production_function(source, name):
    match = re.search(r"(?:static\s+)?(?:inline\s+)?(?:ncclResult_t|flagcxResult_t|MPI_Datatype|MPI_Op|void|bool|stagedBuffer_t)\s+"
                      + re.escape(name) + r"\s*\(", source)
    if match is None:
        raise ValueError("Missing production function " + name)
    opening = source.index("{", match.end())
    depth, end = 1, opening + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[match.start():end]



def generate_native_contracts(output):
    cases = []
    text = '// SDK boundary mocks around actual production CCL callbacks.\n'
    platforms = (
        ('nccl', 'nccl', 'nccl', True), ('rccl', 'rccl', 'nccl', True),
        ('durccl', 'durccl', 'nccl', True), ('ixnccl', 'ixnccl', 'nccl', True),
        ('mccl', 'mccl', 'mccl', True), ('musa_mccl', 'mccl', 'mccl', True),
        ('ppu_pccl', 'ppuPccl', 'pccl', True), ('tccl', 'tccl', 'tccl', True),
        ('hccl', 'hccl', 'Hccl', False), ('cncl', 'cncl', 'cncl', False),
        ('pccl', 'pccl', 'pccl', False), ('xccl', 'xccl', 'bkcl', False),
        ('eccl', 'eccl', 'eccl', False),
    )
    for file, adaptor, sdk, native in platforms:
        source = (ROOT / f'flagcx/adaptor/ccl/{file}_adaptor.cc').read_text()
        ns = file + 'OwnerContract'
        text += f'namespace {ns} {{\n'
        text += 'struct flagcxInnerComm { void *base; }; using flagcxInnerComm_t = flagcxInnerComm *;\n'
        text += 'static void free(void *p) { NativeOwnerProbe::release(p); }\n'
        text += 'static int finalizeSdk(void *p) { EXPECT_EQ(p, (void *)42); ++NativeOwnerProbe::finalizes; return NativeOwnerProbe::result; }\n'
        text += 'static int destroySdk(void *p) { EXPECT_EQ(p, (void *)42); ++NativeOwnerProbe::destroys; return NativeOwnerProbe::result; }\n'
        text += 'static int abortSdk(void *p) { EXPECT_EQ(p, (void *)42); ++NativeOwnerProbe::aborts; return NativeOwnerProbe::result; }\n'
        if file == 'ppu_pccl':
            text += '''struct ppupcclSymbols { int (*pcclCommFinalize)(void *); int (*pcclCommDestroy)(void *); int (*pcclCommAbort)(void *); };
static const ppupcclSymbols api = {finalizeSdk, destroySdk, abortSdk};
static flagcxResult_t ppupcclLoadApi(const ppupcclSymbols **p) { *p = &api; return flagcxSuccess; }
static flagcxResult_t ppupcclResultToFlagcx(int r) { return (flagcxResult_t)r; }
'''
        elif file == 'cncl':
            text += 'static int cnclDestroyComms(void **p, int n) { EXPECT_EQ(n, 1); return destroySdk(*p); }\n'
        elif file == 'xccl':
            text += 'static int bkcl_destroy_context(void *p) { return destroySdk(p); }\n'
        else:
            text += f'static int {sdk}CommDestroy(void *p) {{ return destroySdk(p); }}\n'
            if native:
                text += f'static int {sdk}CommFinalize(void *p) {{ return finalizeSdk(p); }}\n'
        if file in ('hccl', 'cncl', 'pccl'):
            name = {'hccl': 'h2f', 'cncl': 'c2f', 'pccl': 'p2f'}[file]
            text += f'static const int {name}_ret_map[] = {{0,1,2,3,4,5,6,7,8}};\n'
        if file == 'tccl':
            text += 'using tcclResult_t = int;\nstatic flagcxResult_t fromTcclResult(int r) { return (flagcxResult_t)r; }\n'
        if file != 'ppu_pccl' and file != 'hccl':
            abort_name = {'cncl': 'cnclAbortComm', 'xccl': 'bkcl_comm_abort'}.get(file, sdk + 'CommAbort')
            text += f'static int {abort_name}(void *p) {{ return abortSdk(p); }}\n'
        for op in ('Finalize', 'Destroy', 'Abort'):
            text += production_function(source, adaptor + 'AdaptorComm' + op) + '\n'
        if file == 'mccl':
            text += '''using mcclWindow_t = void *;
struct flagcxInnerWindow { mcclWindow_t base; int winFlags; };
using flagcxInnerWindow_t = flagcxInnerWindow *;
static int deregistrations, windowDeregistrations;
static flagcxResult_t flagcxCalloc(flagcxInnerWindow_t *p, int n) {
  *p = (flagcxInnerWindow_t)std::calloc(n, sizeof(**p));
  if (*p == nullptr) return flagcxSystemError;
  NativeOwnerProbe::owners.insert(*p);
  return flagcxSuccess;
}
static int mcclCommRegister(void *comm, void *, size_t, void **handle) {
  EXPECT_EQ(comm, (void *)42); *handle = (void *)43; return 0;
}
static int mcclCommDeregister(void *comm, void *handle) {
  EXPECT_EQ(comm, (void *)42); EXPECT_EQ(handle, (void *)43);
  ++deregistrations; return NativeOwnerProbe::result;
}
static int mcclCommWindowRegister(void *comm, void *, size_t, void **window, int) {
  EXPECT_EQ(comm, (void *)42); *window = (void *)44; return 0;
}
static int mcclCommWindowDeregister(void *comm, void *window) {
  EXPECT_EQ(comm, (void *)42); EXPECT_EQ(window, (void *)44);
  ++windowDeregistrations; return NativeOwnerProbe::result;
}
'''
            for op in ('Register', 'Deregister', 'WindowRegister', 'WindowDeregister'):
                text += production_function(source, adaptor + 'AdaptorComm' + op) + '\n'
        text += 'static void *make() { auto *p = (flagcxInnerComm *)std::calloc(1, sizeof(flagcxInnerComm)); p->base = (void *)42; NativeOwnerProbe::owners.insert(p); return p; }\n'
        text += '}\n'
        cases.append(f'''  {{"{file}", {str(native).lower()}, {ns}::make,
    [](void *p) {{ return {ns}::{adaptor}AdaptorCommFinalize(({ns}::flagcxInnerComm_t)p); }},
    [](void *p) {{ return {ns}::{adaptor}AdaptorCommDestroy(({ns}::flagcxInnerComm_t)p); }},
    [](void *p) {{ return {ns}::{adaptor}AdaptorCommAbort(({ns}::flagcxInnerComm_t)p); }},
    [](void *p) {{ return (({ns}::flagcxInnerComm_t)p)->base != nullptr; }} }}''')
    text += 'static const NativeOwnerContract nativeOwners[] = {\n' + ',\n'.join(cases) + '\n};\n'
    (Path(output) / 'native_owners.h').write_text(text)


def generate_host_contracts(output):
    for vendor in ('mpi', 'gloo', 'bootstrap'):
        source = (ROOT / f'flagcx/adaptor/ccl/{vendor}_adaptor.cc').read_text()
        names = [vendor + 'CleanupOwner', vendor + 'AdaptorGetStagedBuffer',
                 vendor + 'AdaptorCommFinalize', vendor + 'AdaptorCommDestroy']
        names += [vendor + 'AdaptorGroupStart', vendor + 'AdaptorGroupEnd']
        if vendor == 'gloo':
            names.insert(0, 'glooReleaseStagedBuffers')
            names.insert(2, 'glooFindStagedBuffer')
            names[3:3] = ['glooDetachFailedGroup', 'glooWaitForBuffer']
            names[:0] = ['glooInGroup', 'glooHasPending', 'glooPreparePost']
            names += ['glooAdaptorSend', 'glooAdaptorRecv', 'glooAdaptorReduceScatter']
        text = '// Exact production host allocation and lifecycle functions.\n'
        if vendor in ('mpi', 'bootstrap'):
            staging = (INCLUDE / 'host_staging.h').read_text()
            # The fixture supplies a list with deterministic allocation failures.
            text += staging[staging.index('struct hostStagingPool {'):]
            text += '\nstatic hostStagingGroup stagingGroup;\n'
        text += '\n'.join(production_function(source, name) for name in names)
        if vendor == 'bootstrap':
            service = (ROOT / 'flagcx/service/bootstrap.cc').read_text()
            text += '\n' + production_function(service, 'BroadcastBootstrap')
        (Path(output) / (vendor + '_staging.h')).write_text(text + '\n')


EVENT_CONTRACTS = (
    ("cuda", "cuda", "nvidia", "cudaEventCreateWithFlags", "cudaEventDestroy", "cudaSuccess", "cudaEventDefault", "cudaEventDisableTiming"),
    ("hip", "hip", "amd", "hipEventCreateWithFlags", "hipEventDestroy", "hipSuccess", "hipEventDefault", "hipEventDisableTiming"),
    ("duhip", "duhip", "du", "hipEventCreateWithFlags", "hipEventDestroy", "hipSuccess", "hipEventDefault", "hipEventDisableTiming"),
    ("ixcuda", "ixcuda", "iluvatar", "cudaEventCreateWithFlags", "cudaEventDestroy", "cudaSuccess", "cudaEventDefault", "cudaEventDisableTiming"),
    ("musa", "musa", "musa", "musaEventCreateWithFlags", "musaEventDestroy", "musaSuccess", "musaEventDefault", "musaEventDisableTiming"),
    ("maca", "maca", "metax", "mcEventCreateWithFlags", "mcEventDestroy", "mcSuccess", "mcEventDefault", "mcEventDisableTiming"),
    ("mlu", "mlu", "cambricon", "cnrtNotifierCreateWithFlags", "cnrtNotifierDestroy", "cnrtSuccess", "CNRT_NOTIFIER_DEFAULT", "CNRT_NOTIFIER_DISABLE_TIMING_ALL"),
    ("cann", "cann", "ascend", "aclrtCreateEventWithFlag", "aclrtDestroyEvent", "ACL_SUCCESS", "ACL_EVENT_TIME_LINE", "ACL_EVENT_SYNC"),
    ("tops", "tops", "enflame", "topsEventCreateWithFlags", "topsEventDestroy", "topsSuccess", "topsEventDefault", "topsEventDisableTiming"),
    ("ptpu", "ptpu", "sunrise", "tangEventCreateWithFlags", "tangEventDestroy", "tangSuccess", "tangEventDefault", "tangEventDisableTiming"),
    ("tsmicro", "tsmicro", "tsmicro", "txEventCreate", "txEventDestroy", "TX_SUCCESS", None, None),
    ("kunlunxin", "kunlun", "kunlunxin", "cudaEventCreateWithFlags", "cudaEventDestroy", "cudaSuccess", "cudaEventDefault", "cudaEventDisableTiming"),
    ("ppu", "ppu", "ppu", "hggcEventCreateWithFlags", "hggcEventDestroy", "hggcSuccess", "hggcEventDefault", "hggcEventDisableTiming"),
)


def error_macro(header, name):
    lines = (INCLUDE / (header + "_adaptor.h")).read_text().splitlines()
    first = next(i for i, line in enumerate(lines)
                 if line.startswith("#define " + name + "(func)"))
    last = first
    while lines[last].endswith("\\"):
        last += 1
    return "\n".join(lines[first:last + 1])


def generate_event_contracts(output):
    text = "// SDK and allocator boundary mocks around actual platform callbacks.\n"
    cases = []
    for file, adaptor, header, create, destroy, success, default, timing in EVENT_CONTRACTS:
        source = (ROOT / f"flagcx/adaptor/device/{file}_adaptor.cc").read_text()
        namespace = adaptor + "EventContract"
        text += f"namespace {namespace} {{\n"
        text += "struct flagcxEvent { uintptr_t base; };\n"
        text += "typedef flagcxEvent *flagcxEvent_t;\n"
        text += "typedef int hipError_t; typedef int tangError_t; typedef int hggcError_t;\n"
        text += "static void *calloc(size_t n, size_t bytes) { return DeviceEventMock::allocate(n, bytes); }\n"
        text += "static void free(void *p) { DeviceEventMock::release(p); }\n"
        text += f"enum {{ {success} = 0"
        if default:
            text += f", {default} = 7, {timing} = 11"
        text += " };\n"
        args = "uintptr_t *p, unsigned int flags" if default else "uintptr_t *p"
        flags = "flags" if default else "0"
        text += f"static int {create}({args}) {{ return DeviceEventMock::create(p, {flags}); }}\n"
        text += f"static int {destroy}(uintptr_t p) {{ return DeviceEventMock::destroy(p); }}\n"
        macro = "HGGCCHECK" if header == "ppu" else "DEVCHECK"
        if header == "ppu":
            text += "static flagcxResult_t hggcResultToFlagcx(int r) { return r == 0 ? flagcxSuccess : r == 70 ? flagcxInProgress : flagcxUnhandledDeviceError; }\n"
        if header == "iluvatar":
            text += "#define WARN(...) ((void)0)\n"
        text += error_macro(header, macro) + "\n"
        for operation in ("Create", "Destroy"):
            text += production_function(source, adaptor + "AdaptorEvent" + operation) + "\n"
        if header == "iluvatar":
            text += "#undef WARN\n"
        text += f"#undef {macro}\n}} // namespace {namespace}\n"
        expected = "flagcxInProgress" if header == "ppu" else "flagcxUnhandledDeviceError"
        cases.append(f'''  {{"{adaptor}", {7 if default else 0}, {11 if default else 0}, {expected},
    [](void **p, flagcxEventType_t type) {{ return {namespace}::{adaptor}AdaptorEventCreate(({namespace}::flagcxEvent_t *)p, type); }},
    [](void *p) {{ return {namespace}::{adaptor}AdaptorEventDestroy(({namespace}::flagcxEvent_t)p); }} }}''')
    text += "static const DeviceEventContract eventContracts[] = {\n" + ",\n".join(cases) + "\n};\n"
    (Path(output) / "device_events.h").write_text(text)


RUNTIME = r"""
#pragma once
#include <cstddef>
struct hggcStreamImpl;
struct hggcEventImpl;
struct hggcPoolImpl;
using hggcStream_t = hggcStreamImpl *;
using hggcEvent_t = hggcEventImpl *;
using hggcMemPool_t = hggcPoolImpl *;
struct hggcIpcMemHandle_t { char bytes[64]; };
enum hggcError_t { hggcSuccess = 0, hggcErrorInvalidValue = 1, hggcErrorNotReady = 70, hggcErrorUnknown = 99 };
enum hggcMemoryType { hggcMemoryTypeHost, hggcMemoryTypeDevice, hggcMemoryTypeManaged };
struct hggcPointerAttributes {
  int device;
#if FLAGCX_HGGC_HAS_POINTER_TYPE
  hggcMemoryType type;
#else
  hggcMemoryType memoryType;
  bool isManaged;
#endif
};
static hggcError_t pointerStatus = hggcSuccess;
inline hggcError_t hggcGetLastError() { return hggcSuccess; }
inline hggcError_t hggcPointerGetAttributes(hggcPointerAttributes *a, const void *) {
  a->device = 3;
#if FLAGCX_HGGC_HAS_POINTER_TYPE
  a->type = hggcMemoryTypeManaged;
#else
  a->memoryType = hggcMemoryTypeHost;
  a->isManaged = true;
#endif
  return pointerStatus;
}
enum hggcMemcpyKind { hggcMemcpyHostToDevice = 10, hggcMemcpyDeviceToHost,
                      hggcMemcpyDeviceToDevice };
static int memcpyCalls = 0;
static hggcMemcpyKind seenMemcpyKind = hggcMemcpyHostToDevice;
static hggcStream_t seenMemcpyStream = nullptr;
static hggcError_t memcpyStatus = hggcSuccess;
inline hggcError_t hggcMemcpy(void *, const void *, size_t, hggcMemcpyKind kind) {
  ++memcpyCalls; seenMemcpyKind = kind; seenMemcpyStream = nullptr; return memcpyStatus;
}
inline hggcError_t hggcMemcpyAsync(void *, const void *, size_t, hggcMemcpyKind kind, hggcStream_t stream) {
  ++memcpyCalls; seenMemcpyKind = kind; seenMemcpyStream = stream; return memcpyStatus;
}
enum { hggcHostAllocMapped = 1 };
static int mallocCalls = 0;
static int poolMallocCalls = 0;
static hggcError_t mallocStatus = hggcSuccess;
static hggcStream_t seenStream = nullptr;
inline hggcError_t hggcMalloc(void **p, size_t) {
  *p = reinterpret_cast<void *>(2); return mallocStatus;
}
inline hggcError_t hggcHostAlloc(void **p, size_t size, unsigned) {
  return hggcMalloc(p, size);
}
inline hggcError_t hggcHostGetDevicePointer(void **device, void *host, unsigned) {
  *device = host; return hggcSuccess;
}
inline hggcError_t hggcMallocAsync(void **p, size_t, hggcStream_t stream) {
  ++mallocCalls; seenStream = stream;
  *p = reinterpret_cast<void *>(3); return mallocStatus;
}
inline hggcError_t hggcMallocFromPoolAsync(void **p, size_t, hggcMemPool_t pool, hggcStream_t stream) {
  ++poolMallocCalls; seenStream = stream;
  if (pool == nullptr) return hggcErrorInvalidValue;
  *p = reinterpret_cast<void *>(3); return mallocStatus;
}
inline hggcError_t hggcMallocAsync(void **p, size_t size, hggcMemPool_t pool, hggcStream_t stream) {
  return hggcMallocFromPoolAsync(p, size, pool, stream);
}

"""

RUNTIME_TEMPLATES = r"""
// HGGC headers also expose typed wrappers. Taking their addresses with auto
// must not be used to determine whether the SDK provides these APIs.
template <class T> inline hggcError_t hggcMalloc(T **p, size_t size) {
  return hggcMalloc(reinterpret_cast<void **>(p), size);
}
template <class T> inline hggcError_t hggcHostAlloc(T **p, size_t size, unsigned flags) {
  return hggcHostAlloc(reinterpret_cast<void **>(p), size, flags);
}
template <class T> inline hggcError_t hggcHostGetDevicePointer(T **device, void *host, unsigned flags) {
  return hggcHostGetDevicePointer(reinterpret_cast<void **>(device), host, flags);
}
"""

DRIVER = r"""
#pragma once
enum HGresult { HGGC_SUCCESS = 0, HGGC_ERROR_NOT_SUPPORTED = 80, HGGC_ERROR_UNKNOWN = 90 };
"""

PCCL = r"""
#pragma once
#include <hggc_runtime.h>
struct pcclComm;
using pcclComm_t = pcclComm *;
struct pcclUniqueId { char bytes[128]; };
enum pcclResult_t { pcclSuccess = 0, pcclUnhandledHggcError = 21,
 pcclSystemError, pcclInternalError, pcclInvalidArgument, pcclInvalidUsage,
 pcclRemoteError, pcclInProgress, pcclTimeout };
enum pcclDataType_t { pcclInt8 = 30, pcclChar = pcclInt8, pcclUint8, pcclInt32,
 pcclUint32, pcclInt64, pcclUint64, pcclFloat16, pcclFloat32, pcclFloat64, pcclBfloat16 };
enum pcclRedOp_t { pcclSum = 50, pcclProd, pcclMax, pcclMin, pcclAvg };
static pcclResult_t pcclStatus = pcclSuccess, pcclAsyncStatus = pcclSuccess;
static pcclDataType_t seenType = pcclInt8;
static pcclRedOp_t seenOp = pcclSum;
static int collectiveCalls = 0;
extern "C" inline const char *pcclGetErrorString(pcclResult_t) { return "pccl error"; }
extern "C" inline const char *pcclGetLastError(pcclComm_t) { return "last error"; }
extern "C" inline pcclResult_t pcclCommGetAsyncError(pcclComm_t, pcclResult_t *r) {
  *r = pcclAsyncStatus; return pcclStatus;
}
extern "C" inline pcclResult_t pcclAllReduce(const void *, void *, size_t, pcclDataType_t type,
                                pcclRedOp_t op, pcclComm_t, hggcStream_t) {
  seenType = type; seenOp = op; ++collectiveCalls; return pcclStatus;
}
"""

PCCL_SIGNATURES = {
    "pcclGetVersion": "int *",
    "pcclGetUniqueId": "pcclUniqueId *",
    "pcclCommInitRank": "pcclComm_t *, int, pcclUniqueId, int",
    "pcclCommFinalize": "pcclComm_t",
    "pcclCommDestroy": "pcclComm_t",
    "pcclCommAbort": "pcclComm_t",
    "pcclCommCount": "pcclComm_t, int *",
    "pcclCommCuDevice": "pcclComm_t, int *",
    "pcclCommUserRank": "pcclComm_t, int *",
    "pcclReduce": "const void *, void *, size_t, pcclDataType_t, pcclRedOp_t, int, pcclComm_t, hggcStream_t",
    "pcclBroadcast": "const void *, void *, size_t, pcclDataType_t, int, pcclComm_t, hggcStream_t",
    "pcclReduceScatter": "const void *, void *, size_t, pcclDataType_t, pcclRedOp_t, pcclComm_t, hggcStream_t",
    "pcclAllGather": "const void *, void *, size_t, pcclDataType_t, pcclComm_t, hggcStream_t",
    "pcclSend": "const void *, size_t, pcclDataType_t, int, pcclComm_t, hggcStream_t",
    "pcclRecv": "void *, size_t, pcclDataType_t, int, pcclComm_t, hggcStream_t",
    "pcclGroupStart": "",
    "pcclGroupEnd": "",
}

PROJECT = r"""
#pragma once
#include "flagcx_ccl_adaptor.h"
#include "flagcx_device_adaptor.h"
#include <cstdlib>
#include <cstring>
#include <cstdio>
#define FLAGCX_INIT 1
#define INFO(flags, ...) do { std::fprintf(stderr, __VA_ARGS__); std::fputc('\n', stderr); } while (0)
#define WARN(...) INFO(0, __VA_ARGS__)
#define FLAGCXCHECK(call) do { auto r = (call); if (r != flagcxSuccess) return r; } while (0)
#define FLAGCXCHECKGOTO(call, result, label) do { result = (call); if (result != flagcxSuccess) goto label; } while (0)
template <class T> flagcxResult_t flagcxCalloc(T **p, size_t n) {
  *p = static_cast<T *>(std::calloc(n, sizeof(T)));
  return *p ? flagcxSuccess : flagcxSystemError;
}
inline bool flagcxCCLAdaptorNeedSendrecv(size_t n) { return n != 0; }
inline size_t getFlagcxDataTypeSize(flagcxDataType_t) { return 4; }
"""



@unittest.skipUnless(CXX, "C++ compiler required")
class DeviceSelectionTest(unittest.TestCase):
    def compile_selection(self, platform, adaptor, header, mocks, checks):
        # Compile the production function and error macro, with SDK calls mocked.
        production = (ROOT / f"flagcx/adaptor/device/{platform}_adaptor.cc").read_text()
        source = '#include <cassert>\n#include "flagcx.h"\n'
        source += '#define WARN(...) ((void)0)\n'
        source += mocks + "\n" + error_macro(header, "DEVCHECK") + "\n"
        source += production_function(production, adaptor + "AdaptorSetDevice")
        self.compile_and_run(source + "\nint main() {\n" + checks + "\n}\n")

    def compile_and_run(self, source):
        with tempfile.TemporaryDirectory() as folder:
            cpp = Path(folder) / "selection.cc"
            binary = Path(folder) / "selection"
            cpp.write_text(source)
            result = subprocess.run(
                [CXX, "-std=c++11", f"-I{ROOT / 'flagcx/include'}", str(cpp),
                 "-o", str(binary)], text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            result = subprocess.run([str(binary)], text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_iluvatar_runtime_diagnostics_and_stream_rollback(self):
        production = (ROOT / "flagcx/adaptor/device/ixcuda_adaptor.cc").read_text()
        source = r"""
#include "flagcx.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <memory>
struct flagcxStream { int base; };
namespace ix {
enum cudaError_t { cudaSuccess = 0, createFailed = 99, incompatible = 803 };
constexpr unsigned cudaStreamNonBlocking = 1;
static cudaError_t status = cudaSuccess;
static int enumerations, creates, destroys, allocations, frees, warnings, lookups;
static bool failAlloc;
static char message[512];
#define WARN(...) do { ++warnings; std::snprintf(message, sizeof(message), __VA_ARGS__); } while (0)
static const char *cudaGetErrorString(cudaError_t err) {
  ++lookups;
  assert(err == status && err != cudaSuccess);
  return err == incompatible ? "incompatible driver" : "stream creation failed";
}
static cudaError_t cudaGetDeviceCount(int *count) {
  ++enumerations;
  if (status == cudaSuccess) *count = 2;
  return status;
}
static flagcxResult_t flagcxCalloc(flagcxStream_t *out, size_t count) {
  assert(count == 1);
  if (failAlloc) return flagcxSystemError;
  ++allocations;
  *out = new flagcxStream{};
  return flagcxSuccess;
}
static void free(flagcxStream_t stream) {
  ++frees;
  delete stream;
}
static cudaError_t cudaStreamCreateWithFlags(int *stream, unsigned flags) {
  ++creates;
  assert(flags == cudaStreamNonBlocking);
  *stream = status == cudaSuccess ? 42 : -1;
  return status;
}
static cudaError_t cudaStreamDestroy(int stream) {
  ++destroys;
  assert(stream == 42);
  return cudaSuccess;
}
"""
        source += error_macro("iluvatar", "DEVCHECK") + "\n"
        for operation in ("GetDeviceCount", "StreamCreate", "StreamDestroy"):
            source += production_function(production, "ixcudaAdaptor" + operation) + "\n"
        self.compile_and_run(source + r"""
} // namespace ix
int main() {
  using namespace ix;
  int count = 0;
  assert(ixcudaAdaptorGetDeviceCount(&count) == flagcxSuccess);
  assert(count == 2 && enumerations == 1 && warnings == 0 && lookups == 0);
  status = incompatible;
  assert(ixcudaAdaptorGetDeviceCount(&count) == flagcxUnhandledDeviceError);
  assert(enumerations == 2 && warnings == 1 && lookups == 1);
  assert(std::strstr(message, "cudaGetDeviceCount") && std::strstr(message, "error=803"));
  assert(std::strstr(message, "incompatible driver"));

  flagcxStream sentinel{};
  flagcxStream_t stream = &sentinel;
  assert(ixcudaAdaptorStreamCreate(nullptr) == flagcxInvalidArgument);
  failAlloc = true;
  assert(ixcudaAdaptorStreamCreate(&stream) == flagcxSystemError);
  assert(!stream && allocations == 0 && creates == 0 && warnings == 1);
  failAlloc = false;
  status = createFailed;
  stream = &sentinel;
  assert(ixcudaAdaptorStreamCreate(&stream) == flagcxUnhandledDeviceError);
  assert(!stream && allocations == 1 && frees == 1 && creates == 1 && destroys == 0);
  assert(warnings == 2 && lookups == 2);
  assert(std::strstr(message, "cudaStreamCreateWithFlags") && std::strstr(message, "error=99"));
  assert(std::strstr(message, "stream creation failed"));

  status = cudaSuccess;
  assert(ixcudaAdaptorStreamCreate(&stream) == flagcxSuccess);
  assert(stream && stream->base == 42 && creates == 2 && frees == 1);
  assert(ixcudaAdaptorStreamDestroy(stream) == flagcxSuccess);
  assert(destroys == 1 && allocations == 2 && frees == 2);
  assert(warnings == 2 && lookups == 2);
}
""")

    def test_native_device_selection(self):
        # PPU's existing contract below tests its native error conversion too.
        platforms = (
            ("cuda", "cuda", "nvidia", "cuda", "cudaSuccess"),
            ("musa", "musa", "musa", "musa", "musaSuccess"),
            ("hip", "hip", "amd", "hip", "hipSuccess"),
            ("duhip", "duhip", "du", "hip", "hipSuccess"),
            ("ixcuda", "ixcuda", "iluvatar", "cuda", "cudaSuccess"),
            ("maca", "maca", "metax", "mc", "mcSuccess"),
            ("mlu", "mlu", "cambricon", "cnrt", "cnrtSuccess"),
            ("tops", "tops", "enflame", "tops", "topsSuccess"),
            ("ptpu", "ptpu", "sunrise", "tang", "tangSuccess"),
            ("tsmicro", "tsmicro", "tsmicro", "tx", "TX_SUCCESS"),
            ("cann", "cann", "ascend", "aclrt", "ACL_SUCCESS"),
        )
        for platform, adaptor, header, native, success in platforms:
            with self.subTest(platform=platform):
                mocks = r"""
using hipError_t = int;
using tangError_t = int;
static const int SUCCESS = 0;
static int current = 2, selections = 0;
static int selectStatus = SUCCESS;
static bool contextBound = false;
static int SELECT(int device) {
  ++selections;
  if (selectStatus == SUCCESS) {
    current = device;
    contextBound = true;
  }
  return selectStatus;
}
""".replace("SUCCESS", success)
                mocks = mocks.replace("SELECT", native + "SetDevice")
                checks = r"""
// A matching ordinal does not establish this thread's native context.
assert(SET(2) == flagcxSuccess && contextBound && selections == 1);
contextBound = false;
assert(SET(2) == flagcxSuccess && contextBound && selections == 2);
assert(SET(3) == flagcxSuccess && selections == 3 && current == 3);
current = 2; // Applications may change device without going through FlagCX.
assert(SET(3) == flagcxSuccess && selections == 4 && current == 3);
selectStatus = 98;
contextBound = false;
assert(SET(3) == flagcxUnhandledDeviceError && selections == 5 && !contextBound);
assert(SET(-1) == flagcxUnhandledDeviceError && selections == 6 && current == 3);
""".replace("SET", adaptor + "AdaptorSetDevice")
                self.compile_selection(platform, adaptor, header, mocks, checks)

    def test_kunlun_device_selection_checks_both_contexts(self):
        mocks = r"""
static const int cudaSuccess = 0;
static int compatDevice = 2, nativeDevice = 2;
static int compatSets = 0, nativeSets = 0;
static int compatSetStatus = 0, nativeSetStatus = 0;
static bool compatBindsNative = false;
static int cudaSetDevice(int device) {
  ++compatSets;
  if (compatSetStatus == 0) {
    compatDevice = device;
    if (compatBindsNative) nativeDevice = device;
  }
  return compatSetStatus;
}
static int xpu_set_device(int device) {
  ++nativeSets;
  if (nativeSetStatus == 0) nativeDevice = device;
  return nativeSetStatus;
}
"""
        checks = r"""
assert(kunlunAdaptorSetDevice(2) == flagcxSuccess);
assert(compatSets == 1 && nativeSets == 1);
nativeDevice = 1;
assert(kunlunAdaptorSetDevice(2) == flagcxSuccess && compatSets == 2 && nativeSets == 2);
assert(nativeDevice == 2);
compatDevice = 1;
assert(kunlunAdaptorSetDevice(2) == flagcxSuccess && compatSets == 3 && nativeSets == 3);
assert(compatDevice == 2);
assert(kunlunAdaptorSetDevice(3) == flagcxSuccess && compatSets == 4 && nativeSets == 4);
compatBindsNative = true;
assert(kunlunAdaptorSetDevice(4) == flagcxSuccess && compatSets == 5 && nativeSets == 5);
compatSetStatus = 98;
assert(kunlunAdaptorSetDevice(4) == flagcxUnhandledDeviceError);
assert(compatSets == 6 && nativeSets == 5);
compatSetStatus = 0;
compatBindsNative = false;
nativeDevice = 1;
nativeSetStatus = 98;
assert(kunlunAdaptorSetDevice(4) == flagcxUnhandledDeviceError && nativeSets == 6);
assert(compatDevice == 4 && nativeDevice == 1);
nativeSetStatus = 0;
assert(kunlunAdaptorSetDevice(4) == flagcxSuccess && nativeSets == 7 && nativeDevice == 4);
"""
        self.compile_selection("kunlunxin", "kunlun", "kunlunxin", mocks, checks)


@unittest.skipUnless(CXX, "C++ compiler required")
class NixlPluginTest(unittest.TestCase):
    def test_failed_transfer_never_sends_notification(self):
        patch = ROOT / "plugin/nixl/flagcx_p2p_on_nixl_v1.1.0.patch"
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            backend = "src/plugins/flagcx/flagcx_backend.cpp"
            header = "src/plugins/flagcx/flagcx_backend.h"
            subprocess.run(["git", "apply", "--include=" + backend,
                            "--include=" + header, str(patch)],
                           cwd=tmp, check=True)
            source = (tmp / backend).read_text()
            types = (tmp / header).read_text()
            request = types[types.index("class nixlFlagcxReqH :"):]
            request = request[:request.index("\n};") + 3]
            start = source.index("nixlFlagcxEngine::postXfer(")
            end = source.index("nixl_status_t\nnixlFlagcxEngine::releaseReqH(")
            parser = source[source.index("bool\nparseConnectionString"):
                            source.index("nixlFlagcxEngine::nixlFlagcxEngine")]
            cpp = tmp / "check.cc"
            cpp.write_text(r"""
#include "flagcx_p2p.h"
#include <cassert>
#include <iostream>
#include <string>
#include <map>
#include <mutex>
#include <memory>
#include <climits>
#include <cstring>
#define NIXL_ERROR std::cerr
#define NIXL_DEBUG std::cerr
enum nixl_status_t { NIXL_SUCCESS, NIXL_IN_PROG, NIXL_ERR_INVALID_PARAM, NIXL_ERR_BACKEND };
enum nixl_xfer_op_t { NIXL_READ, NIXL_WRITE };
using nixl_blob_t = std::string;
struct nixlBackendReqH { virtual ~nixlBackendReqH() = default; };
struct FlagcxP2pConn {};
""" + request + parser + r"""
struct nixlFlagcxBackendMD { uintptr_t addr; uint64_t mr_id; };
struct nixl_meta_dlist_t {
  struct Item { nixlFlagcxBackendMD *metadataP; size_t len; uintptr_t addr; } entry;
  const Item &operator[](int) const { return entry; }
  size_t descCount() const { return 1; }
};
struct nixl_opt_b_args_t { bool hasNotif; std::string notifMsg; };
struct nixlSerDes {
  std::string msg;
  void addStr(const char *, const std::string &s) { msg = "!" + s; }
  std::string exportStr() { return msg; }
};
struct nixlFlagcxEngine {
  std::string local_agent_name_;
  mutable std::mutex conn_mutex_, mem_mutex_;
  std::map<std::string, FlagcxP2pConn *> connected_agents_;
  std::map<uint64_t, nixlFlagcxBackendMD *> mem_reg_info_;
  nixl_status_t checkXfer(nixlBackendReqH *) const;
  nixl_status_t postXfer(const nixl_xfer_op_t &, const nixl_meta_dlist_t &,
                        const nixl_meta_dlist_t &, const std::string &,
                        nixlBackendReqH *&, const nixl_opt_b_args_t *) const;
};
static bool shared, completed, failNotify;
static int result, sent, posted;
#define flagcxP2pEngineReadVector(...) (++posted, 0)
#define flagcxP2pEngineWriteVector(...) (++posted, 0)
bool flagcxP2pEngineSupportsTransferResult() { return shared; }
bool flagcxP2pEngineXferStatus(FlagcxP2pConn *, uint64_t) {
  assert(!shared);
  return completed;
}
int flagcxP2pEngineTest(FlagcxP2pConn *, uint64_t, int *done) {
  assert(shared);
  *done = completed;
  return result;
}
int flagcxP2pEngineSendNotif(FlagcxP2pConn *, FlagcxP2pNotifyMsg *) {
  ++sent;
  return failNotify ? -1 : 0;
}
nixl_status_t
""" + source[start:end] + r"""
int main() {
  FlagcxP2pConn conn;
  nixlFlagcxReqH request(&conn);
  request.rdma_descs.resize(1);
  nixlBackendReqH *handle = &request;
  nixlFlagcxEngine engine;
  engine.connected_agents_["peer"] = &conn;
  nixlFlagcxBackendMD md{12, 3};
  engine.mem_reg_info_[12] = &md;
  nixl_meta_dlist_t list{{&md, 8, 12}};
  auto post = [&](bool notify, const std::string &msg) {
    nixl_opt_b_args_t opts{notify, msg};
    return engine.postXfer(NIXL_READ, list, list, "peer", handle, &opts);
  };
  for (bool mode : {true, false}) {
    shared = mode;
    sent = 0;
    completed = false;
    result = flagcxSuccess;
    assert(post(true, "alpha") == NIXL_IN_PROG);
    assert(engine.checkXfer(handle) == NIXL_IN_PROG && !sent);
    completed = true;
    if (shared) {
      for (int failure : {flagcxNotSupported, flagcxRemoteError, flagcxInvalidArgument}) {
        result = failure;
        assert(engine.checkXfer(handle) == NIXL_ERR_BACKEND && !sent);
        assert(post(true, "alpha") == NIXL_IN_PROG);
      }
    }
    result = flagcxSuccess;
    assert(engine.checkXfer(handle) == NIXL_SUCCESS && sent == 1);
    assert(post(false, "") == NIXL_IN_PROG);
    assert(engine.checkXfer(handle) == NIXL_SUCCESS && sent == 1);
    assert(post(true, "") == NIXL_IN_PROG);
    assert(engine.checkXfer(handle) == NIXL_SUCCESS && sent == 2);
    assert(engine.checkXfer(handle) == NIXL_SUCCESS && sent == 2);
    constexpr size_t cap = sizeof(FlagcxP2pNotifyMsg::msg);
    assert(post(true, std::string(cap - 1, 'x')) == NIXL_IN_PROG);
    assert(engine.checkXfer(handle) == NIXL_SUCCESS && sent == 3);
    const int before = posted;
    assert(post(true, std::string(cap, 'x')) == NIXL_ERR_INVALID_PARAM);
    assert(posted == before && sent == 3);
    failNotify = true;
    assert(post(true, "beta") == NIXL_IN_PROG);
    assert(engine.checkXfer(handle) == NIXL_ERR_BACKEND && sent == 4);
    assert(engine.checkXfer(handle) == NIXL_ERR_BACKEND && sent == 4);
    failNotify = false;
  }
  std::unique_ptr<char[]> host;
  int port, gpu;
  for (std::string name : {"127.0.0.1", "node", "::1", "2001:1234::1"}) {
    auto prefix = name.find(':') == std::string::npos ? name : "[" + name + "]";
    assert(parseConnectionString(prefix + ":4532?2?5678", host, port, gpu));
    assert(host.get() == name && port == 4532 && gpu == 2);
  }
  for (auto bad : {"[::1:4532?2", "::1:4532?2", "a:0?0", "a:65536?0",
                   "a:42x?0", "a:42?-1", "a:42?0x", "a:42?0?99999"})
    assert(!parseConnectionString(bad, host, port, gpu));
}
""")
            subprocess.run([CXX, "-std=c++17", f"-I{ROOT / 'flagcx/include'}",
                            str(cpp), "-o", str(tmp / "check")], check=True)
            subprocess.run([str(tmp / "check")], check=True, capture_output=True)


@unittest.skipUnless(CXX, "C++ compiler required")
class SdkCompileTest(unittest.TestCase):
    def test_group_wait_header_is_c11_compatible(self):
        source = """#include "group_runner.h"
int main(void) {
    struct flagcxGroupWait wait = {0};
    struct flagcxGroupWait *previous = flagcxGroupWaitBegin(&wait, UINT64_MAX);
    flagcxGroupWaitEnd(previous);
    return wait.timedOut || wait.groupDetached;
}
"""
        subprocess.run([CXX, "-x", "c", "-std=c11", "-fsyntax-only",
                        "-I", str(ROOT / "flagcx/include"),
                        "-I", str(ROOT / "flagcx/runner/include"), "-"],
                       input=source, text=True, check=True)

    def test_sunrise_async_error(self):
        tests = ROOT / "test/unittest/adaptor"
        sdk = tests / "fixtures/sunrise_sdk"
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            # Only the query is driven by the test. Supply the other PCCL
            # entry points so the production adaptor descriptor links intact.
            signatures = dict(
                PCCL_SIGNATURES,
                pcclCommInitAll="pcclComm_t *, int, const int *",
                pcclAllReduce=("const void *, void *, size_t, pcclDataType_t, "
                               "pcclRedOp_t, pcclComm_t, tangStream_t"),
            )
            stubs = [
                f'#include "{sdk / "pccl.h"}"', '#include "tang.h"',
                'inline const char *pcclGetErrorString(pcclResult_t) { return ""; }',
                'inline const char *pcclGetLastError(pcclComm_t) { return ""; }',
            ]
            for name, args in signatures.items():
                args = args.replace("hggcStream_t", "tangStream_t")
                stubs.append(f"inline pcclResult_t {name}({args}) {{ return pcclSuccess; }}")
            (tmp / "pccl.h").write_text("#pragma once\n" + "\n".join(stubs) + "\n")
            shutil.copy(INCLUDE / "sunrise_adaptor.h", tmp)
            (tmp / "adaptor.h").write_text(PROJECT + "\nextern flagcxCCLAdaptor pcclAdaptor;\n")
            (tmp / "alloc.h").write_text('#include "adaptor.h"\n')
            (tmp / "comm.h").touch()
            binary = tmp / "sunrise_async_error"
            subprocess.run([CXX, "-std=c++11", "-DUSE_SUNRISE_ADAPTOR",
                            f"-I{tmp}", f"-I{sdk}", f"-I{INCLUDE}", f"-I{ROOT / 'flagcx/include'}",
                            str(ROOT / "flagcx/adaptor/ccl/pccl_adaptor.cc"),
                            str(tests / "sunrise_async_error.cpp"), "-o", str(binary)], check=True)
            subprocess.run([str(binary)], check=True, cwd=tmp)

    def test_musa_native_finalize_disables_compatibility_destroy(self):
        policy = production_function(
            (ROOT / "flagcx/flagcx.cc").read_text(),
            "builtinCompatFinalize")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "policy.cpp"
            source.write_text('''#include <cassert>
struct flagcxCCLAdaptor {};
static flagcxCCLAdaptor musa_mcclAdaptor, other;
''' + policy + '''
int main() {
  assert(!builtinCompatFinalize(&musa_mcclAdaptor));
  assert(!builtinCompatFinalize(&other));
}
''')
            binary = root / "policy"
            result = subprocess.run(
                [CXX, "-std=c++17", "-DUSE_MUSA_ADAPTOR", str(source), "-o", str(binary)],
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            subprocess.run([str(binary)], check=True)

    def test_mpi_predefined_handles_accept_pointer_and_integer_sdks(self):
        production = (INCLUDE / "mpi_adaptor.h").read_text()
        for pointer in (False, True):
            with self.subTest(pointer=pointer), tempfile.TemporaryDirectory() as folder:
                tmp = Path(folder)
                names = ["CHAR", "UNSIGNED_CHAR", "INT", "UNSIGNED", "LONG_LONG",
                         "UNSIGNED_LONG_LONG", "FLOAT", "DOUBLE", "UINT16_T",
                         "DATATYPE_NULL", "SUM", "PROD", "MAX", "MIN", "OP_NULL"]
                source = '#include <cassert>\n#include <vector>\n#include "flagcx.h"\n'
                source += 'using MPI_Comm = int;\n'
                source += ('using MPI_Datatype = void *; using MPI_Op = void *;\n'
                           if pointer else 'using MPI_Datatype = int; using MPI_Op = int;\n')
                for i, name in enumerate(names):
                    source += (f'static int storage_{name}; static void *MPI_{name} = &storage_{name};\n'
                               if pointer else f'static int MPI_{name} = {i};\n')
                source += 'enum { MPI_ERR_TYPE = 17 };\n'
                for name in ['Allreduce', 'Reduce', 'Bcast', 'Gather', 'Scatter',
                             'Allgather', 'Alltoall', 'Comm_size', 'Reduce_scatter']:
                    source += f'static int MPI_{name}(...) {{ return 0; }}\n'
                source += '\n'.join(production_function(production, name) for name in
                                    ['getFlagcxToMpiDataType', 'getFlagcxToMpiOp', 'callMpi'])
                source += '\nint main() { assert(getFlagcxToMpiDataType(flagcxFloat) == MPI_FLOAT);'
                source += ' assert(getFlagcxToMpiOp(flagcxSum) == MPI_SUM);'
                source += ' assert(getFlagcxToMpiDataType(flagcxBfloat16) == MPI_DATATYPE_NULL); }\n'
                (tmp / 'mpi.cc').write_text(source)
                result = subprocess.run([CXX, '-std=c++11', f'-I{ROOT / "flagcx/include"}',
                                         str(tmp / 'mpi.cc'), '-o', str(tmp / 'test')],
                                        text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                result = subprocess.run([str(tmp / 'test')], text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_native_devcomm_backend_preserves_failed_owner(self):
        for vendor in ('nccl', 'eccl'):
            with self.subTest(vendor=vendor), tempfile.TemporaryDirectory() as folder:
                tmp = Path(folder)
                ccl = (ROOT / f'flagcx/adaptor/ccl/{vendor}_adaptor.cc').read_text()
                backend = (ROOT / f'flagcx/adaptor/device_api/{vendor}_dev_api_backend.cc').read_text()
                source = r'''
#include "flagcx.h"
#include <cstdlib>
#include <cassert>
struct flagcxInnerComm { void *base = (void *)42; };
using flagcxInnerComm_t = flagcxInnerComm *;
struct flagcxInnerDevComm { int base; };
using flagcxInnerDevComm_t = flagcxInnerDevComm *;
struct flagcxComm { flagcxInnerComm_t homoComm; };
struct flagcxDevComm { flagcxInnerDevComm_t devComm; };
using flagcxDevComm_t = flagcxDevComm *;
static int status, frees, closes;
static void releaseWrapper(void *p) { ++frees; std::free(p); }
#define NCCL_VERSION(a,b,c) ((a)*10000+(b)*100+(c))
#define NCCL_VERSION_CODE 22900
#define free releaseWrapper
'''
                if vendor == 'nccl':
                    # Actual native callback also uses comm->base.
                    source += 'static flagcxResult_t ncclDevCommDestroyHelper(void *, int *) { ++closes; return (flagcxResult_t)status; }\n'
                else:
                    source += 'static flagcxResult_t flagcxEcclDevCommDestroy(flagcxInnerComm *, flagcxInnerDevComm *) { ++closes; return (flagcxResult_t)status; }\n'
                source += production_function(ccl, vendor + 'AdaptorDevCommDestroy') + '\n#undef free\n'
                source += 'struct Ccl { flagcxResult_t (*devCommDestroy)(flagcxInnerComm_t, flagcxInnerDevComm_t); };\n'
                source += f'static Ccl sdk = {{{vendor}AdaptorDevCommDestroy}}; static Ccl *cclAdaptors[] = {{nullptr, &sdk}};\n'
                source += '#define flagcxCCLAdaptorDevice 1\n'
                source += production_function(backend, vendor + 'DevApiCommDestroy')
                source += '\nint main() { flagcxInnerComm inner{}; flagcxComm comm{&inner};\n'
                source += 'auto *p = (flagcxInnerDevComm_t)std::calloc(1, sizeof(flagcxInnerDevComm)); p->base = 42; flagcxDevComm dev{p};\n'
                source += 'for (int r : {flagcxInProgress, flagcxRemoteError}) { status = r;\n'
                source += f'assert({vendor}DevApiCommDestroy(&comm, &dev) == r);\n'
                source += 'assert(dev.devComm == p && p->base == 42 && frees == 0); }\nstatus = 0;\n'
                source += f'assert({vendor}DevApiCommDestroy(&comm, &dev) == flagcxSuccess);\n'
                source += f'assert(dev.devComm == nullptr && frees == 1 && closes == 3); assert({vendor}DevApiCommDestroy(&comm, &dev) == flagcxSuccess && closes == 3);\n'
                source += 'inner.base = nullptr; dev.devComm = (flagcxInnerDevComm_t)std::calloc(1, sizeof(flagcxInnerDevComm));\n'
                source += f'assert({vendor}DevApiCommDestroy(&comm, &dev) == flagcxSuccess && dev.devComm == nullptr && frees == 2 && closes == 3); }}\n'
                source = '#include <initializer_list>\n' + source
                (tmp / 'devcomm.cc').write_text(source)
                result = subprocess.run([CXX, '-std=c++11', f'-I{ROOT / "flagcx/include"}',
                                         str(tmp / 'devcomm.cc'), '-o', str(tmp / 'test')],
                                        text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                result = subprocess.run([str(tmp / 'test')], text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_ppu_generated_contracts_use_renamed_callbacks(self):
        with tempfile.TemporaryDirectory() as folder:
            generate_native_contracts(folder)
            contracts = (Path(folder) / 'native_owners.h').read_text()
            for operation in ('Finalize', 'Destroy', 'Abort'):
                self.assertIn('ppuPcclAdaptorComm' + operation, contracts)
                self.assertNotIn('ppupcclAdaptorComm' + operation, contracts)

    def test_ppu_vendor_create_preserves_adaptor_owner(self):
        backend = (ROOT / 'flagcx/adaptor/device_api/ppu_pccl_dev_api_backend.cc').read_text()
        source = r'''
#include "flagcx.h"
#include <cassert>
#include <cstddef>
struct flagcxInnerComm {};
struct flagcxInnerDevComm {};
using flagcxInnerComm_t = flagcxInnerComm *;
using flagcxInnerDevComm_t = flagcxInnerDevComm *;
struct flagcxDevCommRequirements {
  int interSignalCount, interCounterCount;
};
struct flagcxComm { flagcxInnerComm_t homoComm; int nranks, localRanks, rank; };
struct flagcxDevCommInternal {
  flagcxInnerDevComm_t devComm;
  int signalCount, counterCount;
  int nInterPeers, teamRank, nTeamRanks;
};
using flagcxDevComm_t = flagcxDevCommInternal *;
static flagcxInnerDevComm owner;
static flagcxResult_t createResult, destroyResult;
static int destroys;
static flagcxResult_t create(flagcxInnerComm_t, const flagcxDevCommRequirements *, flagcxInnerDevComm_t *out) {
  *out = &owner;
  return createResult;
}
static flagcxResult_t destroy(flagcxInnerComm_t, flagcxInnerDevComm_t p) {
  assert(p == &owner); ++destroys; return destroyResult;
}
struct Ccl {
  flagcxResult_t (*devCommCreate)(flagcxInnerComm_t, const flagcxDevCommRequirements *, flagcxInnerDevComm_t *);
  flagcxResult_t (*devCommDestroy)(flagcxInnerComm_t, flagcxInnerDevComm_t);
};
static Ccl sdk{create, destroy};
static Ccl *cclAdaptors[] = {nullptr, &sdk};
#define flagcxCCLAdaptorDevice 1
'''
        source += production_function(backend, 'pcclDevApiCommCreate') + '\n'
        source += production_function(backend, 'pcclDevApiCommDestroy') + r'''
int main() {
  flagcxInnerComm inner;
  flagcxComm comm{&inner, 4, 2, 3};
  flagcxDevCommInternal dev{};
  flagcxDevCommRequirements reqs{};
  createResult = flagcxSystemError;
  assert(pcclDevApiCommCreate(&comm, &reqs, sizeof(reqs), &dev) == flagcxSystemError);
  assert(dev.devComm == &owner);
  destroyResult = flagcxInProgress;
  assert(pcclDevApiCommDestroy(&comm, &dev) == flagcxInProgress);
  assert(dev.devComm == &owner);
  destroyResult = flagcxRemoteError;
  assert(pcclDevApiCommDestroy(&comm, &dev) == flagcxRemoteError);
  assert(dev.devComm == &owner);
  destroyResult = flagcxSuccess;
  assert(pcclDevApiCommDestroy(&comm, &dev) == flagcxSuccess);
  assert(dev.devComm == nullptr && destroys == 3);
  assert(pcclDevApiCommDestroy(&comm, &dev) == flagcxSuccess && destroys == 3);
  createResult = flagcxSuccess;
  reqs.interSignalCount = 8;
  reqs.interCounterCount = 3;
  assert(pcclDevApiCommCreate(&comm, &reqs, sizeof(reqs), &dev) == flagcxSuccess);
  assert(dev.signalCount == reqs.interSignalCount);
  assert(dev.counterCount == reqs.interCounterCount);
  assert(dev.nInterPeers == 1 && dev.teamRank == 1 && dev.nTeamRanks == 2);
  assert(pcclDevApiCommDestroy(&comm, &dev) == flagcxSuccess && destroys == 4);
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / 'owner.cc', Path(folder) / 'owner'
            cpp.write_text(source)
            result = subprocess.run([CXX, '-std=c++17', f'-I{ROOT / "flagcx/include"}',
                                     str(cpp), '-o', str(binary)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            result = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_ppu_vendor_cache_failure_keeps_retryable_owner(self):
        backend = (ROOT / 'flagcx/adaptor/device_api/ppu_pccl_dev_api_backend.cc').read_text()
        source = r'''
#include "flagcx.h"
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <pthread.h>
#include <unordered_set>
struct flagcxDevCommInternal {
  void *cachedDevicePtr, *cachedNetContextsPtr, *cachedGridBarrierPtr;
  bool cachedDevicePtrReady;
  pthread_mutex_t cachedPtrMutex;
};
struct flagcxDevMemInternal {
  void *cachedDevicePtr;
  bool cachedDevicePtrReady;
  pthread_mutex_t cachedPtrMutex;
};
using flagcxDevComm_t = flagcxDevCommInternal *;
using flagcxDevMem_t = flagcxDevMemInternal *;
struct flagcxDevComm {
  void *_netContexts;
  unsigned int *_gridBarrierState;
  int _contextCount;
  explicit flagcxDevComm(const flagcxDevCommInternal &) : _netContexts(nullptr), _gridBarrierState(nullptr), _contextCount(1) {}
};
struct flagcxDevMem { explicit flagcxDevMem(const flagcxDevMemInternal &) {} };
static std::unordered_set<void *> live;
static int allocs, copies, failCopy;
static bool failSet, failFree, failSync;
static flagcxResult_t allocate(void **p, size_t n, flagcxMemType_t, flagcxStream_t) {
  *p = std::malloc(n); assert(*p); ++allocs; assert(live.insert(*p).second); return flagcxSuccess;
}
static flagcxResult_t release(void *p, flagcxMemType_t, flagcxStream_t) {
  assert(live.count(p));
  if (failFree) return flagcxRemoteError;
  assert(live.erase(p) == 1); std::free(p); return flagcxSuccess;
}
static flagcxResult_t set(void *p, int v, size_t n, flagcxMemType_t, flagcxStream_t) {
  if (failSet) return flagcxSystemError;
  std::memset(p, v, n); return flagcxSuccess;
}
static flagcxResult_t copy(void *p, const void *q, size_t n, int, flagcxStream_t, void *) {
  if (++copies == failCopy) return flagcxSystemError;
  std::memcpy(p, q, n); return flagcxSuccess;
}
static flagcxResult_t sync() { return failSync ? flagcxSystemError : flagcxSuccess; }
struct Device {
  decltype(&allocate) deviceMalloc;
  decltype(&release) deviceFree;
  decltype(&set) deviceMemset;
  decltype(&copy) deviceMemcpy;
  decltype(&sync) deviceSynchronize;
};
static Device sdk{allocate, release, set, copy, sync};
static Device *deviceAdaptor = &sdk;
static size_t flagcxDevNetSizeOf() { return 8; }
static void flagcxDevNetLaunchConstruct(void *, void *, int, void *) {}
#define FLAGCXCHECKGOTO(call, result, label) do { result = (call); if (result != flagcxSuccess) goto label; } while (0)
'''
        backend += (INCLUDE / 'device_api/dev_api_cache.h').read_text()
        backend += (INCLUDE / 'device_api/gin_dev_api_cache.h').read_text()
        for name in ('flagcxFreeCommCacheLocked', 'flagcxFreeMemCacheLocked',
                     'pcclDevApiCommGetDevicePtr', 'flagcxGetGinCommCache', 'flagcxFreeCommCache',
                     'pcclDevApiMemGetDevicePtr', 'flagcxGetMemCache', 'flagcxFreeMemCache'):
            source += production_function(backend, name) + '\n'
        source += r'''
static void checkComm(decltype(&flagcxGetGinCommCache) getComm) {
  // Inject failures in grid initialization, host copy, net pointer patching,
  // and synchronization.
  for (int stage = 0; stage < 4; ++stage) {
    flagcxDevCommInternal dev{};
    assert(pthread_mutex_init(&dev.cachedPtrMutex, nullptr) == 0);
    copies = 0; failSet = stage == 0; failCopy = stage == 1 ? 1 : stage == 2 ? 2 : 0;
    failSync = stage == 3; failFree = true;
    void *out = (void *)1;
    assert(getComm(&dev, &out) == flagcxSystemError);
    assert(out == nullptr && !dev.cachedDevicePtrReady && !live.empty());
    int before = allocs;
    assert(getComm(&dev, &out) == flagcxRemoteError);
    assert(out == nullptr && allocs == before && !dev.cachedDevicePtrReady);
    failSet = failFree = failSync = false; failCopy = 0;
    assert(getComm(&dev, &out) == flagcxSuccess);
    assert(out != nullptr && dev.cachedDevicePtrReady && live.size() == 3);
    before = allocs;
    void *again = nullptr;
    assert(getComm(&dev, &again) == flagcxSuccess);
    assert(again == out && allocs == before);
    failFree = true;
    assert(flagcxFreeCommCache(&dev) == flagcxRemoteError);
    assert(!dev.cachedDevicePtrReady);
    assert(getComm(&dev, &out) == flagcxRemoteError && out == nullptr);
    failFree = false;
    assert(flagcxFreeCommCache(&dev) == flagcxSuccess && live.empty());
    assert(flagcxFreeCommCache(&dev) == flagcxSuccess);
    pthread_mutex_destroy(&dev.cachedPtrMutex);
  }
}
static void checkMem(decltype(&flagcxGetMemCache) getMem) {
  flagcxDevMemInternal mem{};
  assert(pthread_mutex_init(&mem.cachedPtrMutex, nullptr) == 0);
  copies = 0; failCopy = 1; failFree = true;
  void *out = (void *)1;
  assert(getMem(&mem, &out) == flagcxSystemError);
  assert(out == nullptr && mem.cachedDevicePtr && !mem.cachedDevicePtrReady && live.size() == 1);
  int before = allocs;
  assert(getMem(&mem, &out) == flagcxRemoteError && allocs == before);
  failFree = false; failCopy = 0;
  assert(getMem(&mem, &out) == flagcxSuccess && mem.cachedDevicePtrReady);
  assert(live.size() == 1 && out == mem.cachedDevicePtr);
  assert(flagcxFreeMemCache(&mem) == flagcxSuccess && live.empty());
  assert(flagcxFreeMemCache(&mem) == flagcxSuccess);
  pthread_mutex_destroy(&mem.cachedPtrMutex);
}
int main() {
  assert(flagcxFreeCommCache(nullptr) == flagcxSuccess);
  assert(flagcxFreeMemCache(nullptr) == flagcxSuccess);
  checkComm(pcclDevApiCommGetDevicePtr);
  checkComm(flagcxGetGinCommCache);
  checkMem(pcclDevApiMemGetDevicePtr);
  checkMem(flagcxGetMemCache);
}
'''
        with tempfile.TemporaryDirectory() as folder:
            cpp, binary = Path(folder) / 'cache.cc', Path(folder) / 'cache'
            cpp.write_text(source)
            result = subprocess.run([CXX, '-std=c++17', '-pthread', f'-I{ROOT / "flagcx/include"}',
                                     str(cpp), '-o', str(binary)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            result = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_eccl_runtime_only_and_full_sdk_use_actual_adaptor(self):
        for full in (False, True):
            with self.subTest(full=full), tempfile.TemporaryDirectory() as folder:
                tmp = Path(folder)
                (tmp / "tops").mkdir()
                (tmp / "tops/tops_runtime.h").write_text(r"""
#pragma once
#include <cstdlib>
using topsDeviceProp_t = int;
using topsStream_t = void *;
using topsEvent_t = void *;
struct topsIpcMemHandle_t { char bytes[64]; };
enum { topsSuccess = 0 };
static int topsAllocs, topsFrees;
static int topsMalloc(void **p, size_t n) { ++topsAllocs; *p = malloc(n); return 0; }
static int topsFree(void *p) { ++topsFrees; free(p); return 0; }
""")
                (tmp / "eccl.h").write_text(r"""
#pragma once
#include <cstdlib>
using ecclComm_t = void *;
using ecclResult_t = int;
using ecclDataType_t = int;
using ecclRedOp_t = int;
struct ecclUniqueId { char bytes[128]; };
enum { ecclInvalidUsage = 5 };
static int ecclGetVersion(...) { return 0; }
static int ecclGetUniqueId(...) { return 0; }
static const char *ecclGetErrorString(...) { return "stub"; }
static const char *ecclGetLastError(...) { return "stub"; }
static int ecclCommInitRank(...) { return 0; }
static int ecclCommDestroy(...) { return 0; }
static int ecclCommAbort(...) { return 0; }
static int ecclCommCount(...) { return 0; }
static int ecclCommDevice(...) { return 0; }
static int ecclCommUserRank(...) { return 0; }
static int ecclCommGetAsyncError(...) { return 0; }
static int ecclReduce(...) { return 0; }
static int ecclGather(...) { return 0; }
static int ecclScatter(...) { return 0; }
static int ecclBroadcast(...) { return 0; }
static int ecclAllReduce(...) { return 0; }
static int ecclReduceScatter(...) { return 0; }
static int ecclAllGather(...) { return 0; }
static int ecclAlltoall(...) { return 0; }
static int ecclAlltoAllv(...) { return 0; }
static int ecclSend(...) { return 0; }
static int ecclRecv(...) { return 0; }
static int ecclGroupStart(...) { return 0; }
static int ecclGroupEnd(...) { return 0; }
""")
                if full:
                    (tmp / "eccl_device.h").write_text(r"""
#pragma once
struct ecclDevComm_t { int value; };
using ecclWindow_t = void *;
struct ecclCommProperties_t { int deviceApiSupport, multimemSupport; };
#define ECCL_COMM_PROPERTIES_INITIALIZER {1, 1}
struct ecclDevCommRequirements_t {
 int barrierCount, lsaBarrierCount, lsaLLA2ABlockCount, lsaLLA2ASlotCount;
 int ginContextCount, railGinBarrierCount, ginSignalCount, ginCounterCount, ginConnectionType;
};
#define ECCL_DEV_COMM_REQUIREMENTS_INITIALIZER {}
enum { ECCL_GIN_CONNECTION_FULL = 7 };
static int nativeAllocs, nativeFrees, closes, closeResult;
static ecclDevCommRequirements_t seenReqs;
static int ecclMemAlloc(void **p, size_t n) { ++nativeAllocs; *p = malloc(n); return 0; }
static int ecclMemFree(void *p) { ++nativeFrees; free(p); return 0; }
static int ecclCommWindowRegister(void *, void *, size_t, void **p, int) { *p = (void *)42; return 0; }
static int ecclCommWindowDeregister(void *, void *) { ++closes; return closeResult; }
static int ecclCommQueryProperties(void *, ecclCommProperties_t *) { return 0; }
static int ecclDevCommCreate(void *, const ecclDevCommRequirements_t *r, ecclDevComm_t *p) { seenReqs = *r; p->value = 42; return 0; }
static int ecclDevCommDestroy(void *, ecclDevComm_t *) { ++closes; return closeResult; }
""")
                (tmp / "adaptor.h").write_text(PROJECT)
                (tmp / "alloc.h").write_text('#include "adaptor.h"\n')
                (tmp / "comm.h").write_text('#define FLAGCX_DEVICE_CTA_COUNT 8\n')
                cpp = tmp / "eccl.cc"
                cpp.write_text('#include <cassert>\n#include "'
                               + str(ROOT / 'flagcx/adaptor/ccl/eccl_adaptor.cc') + '"\n'
                               + r"""
int main() {
 assert(ecclAdaptor.devCommCreate != nullptr);
 assert(ecclAdaptor.devCommDestroy != nullptr);
 void *p = nullptr;
 assert(ecclAdaptorMemAlloc(&p, 64) == flagcxSuccess && p);
 assert(ecclAdaptorMemFree(p) == flagcxSuccess);
 flagcxInnerComm comm{}; flagcxDevCommRequirements reqs{};
 comm.base = (decltype(comm.base))42;
 flagcxInnerDevComm_t device = nullptr;
 flagcxInnerWindow_t win = nullptr;
#ifdef FLAGCX_ENFLAME_DEVICE_API
 assert(nativeAllocs == 1 && nativeFrees == 1 && topsAllocs == 0);
 assert(ecclAdaptorDevCommReqsInit(&comm, &reqs) == flagcxSuccess);
 reqs.interContextCount = 2; reqs.interBarrierCount = 3; reqs.interSignalCount = 5; reqs.interCounterCount = 4;
 assert(ecclAdaptorDevCommCreate(&comm, &reqs, &device) == flagcxSuccess);
 assert(seenReqs.ginContextCount == 2 && seenReqs.railGinBarrierCount == 3 && seenReqs.ginSignalCount == 5 && seenReqs.ginCounterCount == 4);
 closeResult = flagcxRemoteError;
 assert(ecclAdaptorDevCommDestroy(&comm, device) == flagcxRemoteError);
 assert(device->base.value == 42);
 closeResult = 0;
 assert(ecclAdaptorDevCommDestroy(&comm, device) == flagcxSuccess);
 assert(ecclAdaptorCommWindowRegister(&comm, (void *)1, 64, &win, 0) == flagcxSuccess);
 closeResult = flagcxRemoteError;
 assert(ecclAdaptorCommWindowDeregister(&comm, win) == flagcxRemoteError);
 assert(win->base == (void *)42);
 closeResult = 0;
 assert(ecclAdaptorCommWindowDeregister(&comm, win) == flagcxSuccess);
#else
 assert(topsAllocs == 1 && topsFrees == 1);
 assert(ecclAdaptorDevCommReqsInit(&comm, &reqs) == flagcxNotSupported);
 assert(ecclAdaptorDevCommCreate(&comm, &reqs, &device) == flagcxNotSupported && device == nullptr);
 assert(ecclAdaptorCommWindowRegister(&comm, (void *)1, 64, &win, 0) == flagcxNotSupported && win == nullptr);
#endif
}
""")
                cmd = [CXX, '-std=c++17', '-DUSE_ENFLAME_ADAPTOR',
                       f'-I{tmp}', f'-I{INCLUDE}', f'-I{ROOT / "flagcx/include"}',
                       str(cpp), '-o', str(tmp / 'test')]
                if full:
                    cmd.insert(1, '-DFLAGCX_ENFLAME_DEVICE_API')
                result = subprocess.run(cmd, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                result = subprocess.run([str(tmp / 'test')], text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_builtin_comm_name_callbacks(self):
        paths = sorted((ROOT / "flagcx/adaptor/ccl").glob("*_adaptor.cc"))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(adaptor=path.stem):
                source = re.sub(r"//[^\n]*", "", path.read_text())
                table = re.search(r"struct flagcxCCLAdaptor\s+\w+\s*=\s*\{(.*?)\};",
                                  source, re.DOTALL)
                self.assertIsNotNone(table)
                expected = ("hcclAdaptorCommGetName" if path.stem == "hccl_adaptor"
                            else "flagcxCCLAdaptorUnsupportedCommGetName")
                self.assertIn(expected, [entry.strip() for entry in table[1].split(",")])

    def test_hccl_comm_name_with_and_without_sdk_symbol(self):
        hccl = (ROOT / "flagcx/adaptor/ccl/hccl_adaptor.cc").read_text()
        pragma = re.search(r"(?m)^#pragma[ \t]+weak[ \t]+HcclGetCommName[ \t]*$", hccl)
        self.assertIsNotNone(pragma, "HcclGetCommName must be optional in the production adaptor")
        source = r'''
#include "flagcx.h"
#include <cassert>
#include <cstring>
#include <map>
using HcclResult = int;
using HcclComm = void *;
constexpr HcclResult HCCL_SUCCESS = 0;
constexpr size_t COMM_NAME_MAX_LENGTH = 128;
struct flagcxInnerComm { HcclComm base; };
using flagcxInnerComm_t = flagcxInnerComm *;
std::map<HcclResult, flagcxResult_t> h2f_ret_map = {{1, flagcxInvalidArgument}};
extern "C" HcclResult HcclGetCommName(HcclComm, char *);
''' + pragma[0] + "\n" + production_function(hccl, "hcclResultToFlagcx") + "\n"
        source += production_function(hccl, "hcclAdaptorCommGetName") + r'''
static int handle;
#ifdef WITH_COMM_NAME
static HcclResult sdkResult = HCCL_SUCCESS;
static char sdkName[COMM_NAME_MAX_LENGTH] = "group";
extern "C" HcclResult HcclGetCommName(HcclComm comm, char *name) {
  assert(comm == &handle);
  std::memcpy(name, sdkName, sizeof(sdkName));
  return sdkResult;
}
#endif
int main() {
  flagcxInnerComm comm{&handle}, empty{nullptr};
  char name[sizeof("group")] = {};
  assert(hcclAdaptorCommGetName(nullptr, name, sizeof(name)) == flagcxInvalidArgument);
  assert(hcclAdaptorCommGetName(&empty, name, sizeof(name)) == flagcxInvalidArgument);
  assert(hcclAdaptorCommGetName(&comm, nullptr, sizeof(name)) == flagcxInvalidArgument);
  assert(hcclAdaptorCommGetName(&comm, name, 0) == flagcxInvalidArgument);
#ifdef WITH_COMM_NAME
  assert(hcclAdaptorCommGetName(&comm, name, sizeof(name)) == flagcxSuccess);
  assert(std::strcmp(name, "group") == 0);
  assert(hcclAdaptorCommGetName(&comm, name, sizeof(name) - 1) == flagcxInvalidArgument);
  sdkName[0] = '\0';
  assert(hcclAdaptorCommGetName(&comm, name, sizeof(name)) == flagcxInternalError);
  std::memset(sdkName, 'X', sizeof(sdkName));
  assert(hcclAdaptorCommGetName(&comm, name, sizeof(name)) == flagcxInternalError);
  sdkResult = 1;
  assert(hcclAdaptorCommGetName(&comm, name, sizeof(name)) == flagcxInvalidArgument);
  sdkResult = 1041;
  assert(hcclAdaptorCommGetName(&comm, name, sizeof(name)) == flagcxUnhandledCCLError);
#else
  assert(hcclAdaptorCommGetName(&comm, name, sizeof(name)) == flagcxNotSupported);
#endif
}
'''
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "comm_name.cc"
            path.write_text(source)
            binary = path.with_suffix("")
            for present in (False, True):
                with self.subTest(sdk_symbol=present):
                    flags = ["-DWITH_COMM_NAME"] if present else []
                    if not present and os.sys.platform == "darwin":
                        flags.append("-Wl,-U,_HcclGetCommName")
                    cmd = [CXX, "-std=c++17", "-Wall", "-Wextra", "-Werror", *flags,
                           f"-I{ROOT / 'flagcx/include'}", str(path), "-o", str(binary)]
                    result = subprocess.run(cmd, text=True, capture_output=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    subprocess.run([str(binary)], check=True)


@unittest.skipUnless(CXX, "C++ compiler required")
class PpuAdaptorTest(unittest.TestCase):
    def compile_and_run(self, source, missing_pccl_symbol=None, fail_open=False,
                        runtime_env=None):
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            (tmp / "hggc_runtime.h").write_text(RUNTIME + RUNTIME_TEMPLATES)
            (tmp / "hggc.h").write_text(DRIVER)
            pccl = PCCL + "\n".join(
                f'extern "C" inline pcclResult_t {name}({args}) {{ return pcclStatus; }}'
                for name, args in PCCL_SIGNATURES.items()
            )
            # Keep native symbol names visible to dlsym in this host fixture.
            names = list(PCCL_SIGNATURES) + ["pcclGetErrorString", "pcclGetLastError",
                                              "pcclCommGetAsyncError", "pcclAllReduce"]
            pccl += "\n" + "\n".join(
                f"auto volatile fixture_{name} = &{name};"
                for name in names if name != missing_pccl_symbol
            )
            (tmp / "pccl.h").write_text(pccl)
            (tmp / "adaptor.h").write_text(PROJECT)
            (tmp / "alloc.h").write_text('#include "adaptor.h"\n')
            for name in ("comm.h", "param.h"):
                (tmp / name).write_text("")
            cpp = tmp / "test.cc"
            cpp.write_text(r"""
#include <cassert>
#include <cstdlib>
#include <dlfcn.h>
static int openLibraryCalls = 0;
static int seenLoadFlags = 0;
static int kernelEnabledAtOpen = -1;
void *flagcxOpenLib(const char *path, int flags,
                   void (*error_handler)(const char *, int, const char *)) {
  ++openLibraryCalls;
  seenLoadFlags = flags;
  const char *enabled = std::getenv("PCCL_ENABLE_EXT_KERNEL");
  if (enabled == nullptr) enabled = std::getenv("NCCL_ENABLE_EXT_KERNEL");
  kernelEnabledAtOpen = enabled == nullptr ? 1 : std::atoi(enabled);
  if (""" + str(int(fail_open)) + r""") {
    error_handler(path, 0, "fixture library missing");
    return nullptr;
  }
  return dlopen(nullptr, RTLD_NOW);
}
""" + source)
            command = [CXX, "-std=c++11", "-DUSE_PPU_ADAPTOR",
                       f"-I{tmp}", f"-I{INCLUDE}",
                       f"-I{ROOT / 'flagcx/include'}", str(cpp),
                       f"-I{ROOT / 'flagcx/service/include'}", "-rdynamic",
                       "-o", str(tmp / "test")]
            if os.sys.platform == "linux":
                command += ["-ldl", "-pthread"]
            result = subprocess.run(command, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            env = {key: value for key, value in os.environ.items()
                   if key not in ("PCCL_ENABLE_EXT_KERNEL", "NCCL_ENABLE_EXT_KERNEL")}
            env.update(runtime_env or {})
            result = subprocess.run([str(tmp / "test")], env=env,
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_pccl_defaults_to_builtin_kernels_before_loading(self):
        source = '#include "' + str(ROOT / 'flagcx/adaptor/ccl/ppu_pccl_adaptor.cc') + '"\n'
        settings = [
            ({}, 0),
            ({"PCCL_ENABLE_EXT_KERNEL": ""}, 0),
            ({"NCCL_ENABLE_EXT_KERNEL": ""}, 0),
            ({"PCCL_ENABLE_EXT_KERNEL": "1"}, 1),
            ({"NCCL_ENABLE_EXT_KERNEL": "1"}, 1),
            ({"PCCL_ENABLE_EXT_KERNEL": "0", "NCCL_ENABLE_EXT_KERNEL": "1"}, 0),
        ]
        for env, expected in settings:
            with self.subTest(settings=env):
                self.compile_and_run(source + f"""
int main() {{
  assert(ppuPcclAdaptorGetVersion(nullptr) == flagcxSuccess);
  assert(kernelEnabledAtOpen == {expected});
}}
""", runtime_env=env)

    def test_pccl_enum_mapping_and_async_error_output(self):
        source = '#include "' + str(ROOT / 'flagcx/adaptor/ccl/ppu_pccl_adaptor.cc') + '"\n'
        self.compile_and_run(source + r"""
int main() {
 flagcxInnerComm comm{};
  flagcxStream stream{};
  assert(ppuPcclAdaptorAllReduce(nullptr, nullptr, 1, flagcxFloat32,
                               flagcxMax, &comm, &stream) == flagcxSuccess);
  assert(seenType == pcclFloat32 && seenOp == pcclMax);
  assert(ppuPcclAdaptorAllReduce(nullptr, nullptr, 1, flagcxNumTypes,
                               flagcxMax, &comm, &stream) == flagcxInvalidArgument);
  assert(collectiveCalls == 1);
  assert(ppuPcclAdaptorAllReduce(nullptr, nullptr, 1, flagcxFloat32,
                               flagcxNumRedOps, &comm, &stream) == flagcxInvalidArgument);
  assert(collectiveCalls == 1);
  pcclStatus = pcclTimeout;
  assert(ppuPcclAdaptorGetVersion(nullptr) == flagcxUnhandledCCLError);
  pcclStatus = pcclUnhandledHggcError;
  assert(ppuPcclAdaptorGetVersion(nullptr) == flagcxUnhandledDeviceError);
  flagcxResult_t async = flagcxRemoteError;
  assert(ppuPcclAdaptorCommGetAsyncError(&comm, &async) == flagcxUnhandledDeviceError);
  assert(async == flagcxRemoteError);
  pcclStatus = pcclSuccess;
  pcclAsyncStatus = pcclTimeout;
  assert(ppuPcclAdaptorCommGetAsyncError(&comm, &async) == flagcxSuccess);
  assert(async == flagcxUnhandledCCLError);
  assert(ppuPcclAdaptorCommGetAsyncError(&comm, nullptr) == flagcxInvalidArgument);
  assert(openLibraryCalls == 1);
  assert((seenLoadFlags & RTLD_NOW) != 0);
  assert((seenLoadFlags & RTLD_GLOBAL) == 0);
#ifdef RTLD_DEEPBIND
  assert((seenLoadFlags & RTLD_DEEPBIND) != 0);
#endif
}
""")

    def test_pccl_loader_reports_missing_library_and_symbol(self):
        source = '#include "' + str(ROOT / 'flagcx/adaptor/ccl/ppu_pccl_adaptor.cc') + '"\n'
        source += r"""
int main() {
  int version = -1;
  assert(ppuPcclAdaptorGetVersion(&version) == flagcxSystemError);
  assert(version == -1);
  flagcxInnerComm comm{};
  flagcxStream stream{};
  assert(ppuPcclAdaptorAllReduce(nullptr, nullptr, 1, flagcxFloat32,
                               flagcxSum, &comm, &stream) == flagcxSystemError);
  assert(collectiveCalls == 0);
  assert(ppuPcclAdaptorGetErrorString(flagcxSystemError) != nullptr);
}
"""
        with self.subTest(failure="library"):
            self.compile_and_run(source, fail_open=True)
        with self.subTest(failure="symbol"):
            self.compile_and_run(source, missing_pccl_symbol="pcclGroupEnd")

    def test_pccl_loader_initializes_once_across_threads(self):
        source = '#include "' + str(ROOT / 'flagcx/adaptor/ccl/ppu_pccl_adaptor.cc') + '"\n'
        self.compile_and_run(source + r"""
#include <thread>
#include <vector>
int main() {
  std::vector<std::thread> threads;
  for (int i = 0; i < 16; ++i)
    threads.emplace_back([] {
      int version = 0;
      assert(ppuPcclAdaptorGetVersion(&version) == flagcxSuccess);
    });
  for (auto &thread : threads) thread.join();
  assert(openLibraryCalls == 1);
}
""")

    @unittest.skipUnless(os.sys.platform == "linux", "ELF/glibc loading contract")
    def test_pccl_and_u2mm_symbol_scopes_in_both_load_orders(self):
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            (tmp / "hggc_runtime.h").write_text(RUNTIME + RUNTIME_TEMPLATES)
            (tmp / "hggc.h").write_text(DRIVER)
            pccl = PCCL + "\n".join(
                f'extern "C" inline pcclResult_t {name}({args}) {{ return pcclStatus; }}'
                for name, args in PCCL_SIGNATURES.items()
            )
            (tmp / "pccl.h").write_text(pccl)
            (tmp / "adaptor.h").write_text(PROJECT)
            (tmp / "alloc.h").write_text('#include "adaptor.h"\n')
            (tmp / "comm.h").write_text("")
            names = list(PCCL_SIGNATURES) + ["pcclGetErrorString", "pcclGetLastError",
                                              "pcclCommGetAsyncError", "pcclAllReduce"]
            (tmp / "pccl.cc").write_text('#include "pccl.h"\n' + "\n".join(
                f"auto volatile fixture_{name} = &{name};" for name in names
            ) + r"""
extern "C" {
// Reproduce the vendor data symbol that collides with a real U2MM function.
int (*u2mm_get_default_alloc_config)();
static int private_config() { return 17; }
int check_private_binding() {
  u2mm_get_default_alloc_config = private_config;
  return u2mm_get_default_alloc_config();
}
}
""")
            (tmp / "u2mm.cc").write_text(
                'extern "C" int u2mm_get_default_alloc_config() { return 42; }\n')
            (tmp / "barex.cc").write_text(r"""
extern "C" int u2mm_get_default_alloc_config();
extern "C" int register_host_mr() {
  return u2mm_get_default_alloc_config();
}
""")
            utils = (ROOT / "flagcx/service/utils.cc").read_text()
            begin = utils.index("void *flagcxOpenLib(")
            end = utils.index("\n}\n", begin) + 3
            main = r"""
#include <cassert>
#include <cerrno>
#include <cstring>
#include <dlfcn.h>
""" + utils[begin:end]
            main += '#include "' + str(ROOT / 'flagcx/adaptor/ccl/ppu_pccl_adaptor.cc') + '"\n'
            main += r"""
int main(int argc, char **argv) {
  assert(argc == 2);
  void *barex = nullptr;
  if (strcmp(argv[1], "barex-first") == 0) {
    barex = dlopen("libbarex_fixture.so", RTLD_NOW | RTLD_GLOBAL);
    assert(barex != nullptr);
  }
  int version = 0;
  assert(ppuPcclAdaptorGetVersion(&version) == flagcxSuccess);
  // A second dlopen must not promote the locally opened PCCL to global.
  void *pccl = dlopen("libpccl.so.2", RTLD_NOW | RTLD_NOLOAD);
  assert(pccl != nullptr);
  auto check = reinterpret_cast<int (*)()>(dlsym(pccl, "check_private_binding"));
  assert(check != nullptr && check() == 17);
  if (barex == nullptr) {
    assert(dlsym(RTLD_DEFAULT, "u2mm_get_default_alloc_config") == nullptr);
    barex = dlopen("libbarex_fixture.so", RTLD_NOW | RTLD_GLOBAL);
    assert(barex != nullptr);
  }
  auto reg = reinterpret_cast<int (*)()>(dlsym(barex, "register_host_mr"));
  assert(reg != nullptr && reg() == 42);
  assert(dlsym(RTLD_DEFAULT, "u2mm_get_default_alloc_config") !=
         dlsym(pccl, "u2mm_get_default_alloc_config"));
}
"""
            (tmp / "main.cc").write_text(main)
            common = [CXX, "-std=c++11", "-DUSE_PPU_ADAPTOR", f"-I{tmp}",
                      f"-I{INCLUDE}", f"-I{ROOT / 'flagcx/include'}",
                      f"-I{ROOT / 'flagcx/service/include'}"]
            commands = [
                common + ["-shared", "-fPIC", str(tmp / "pccl.cc"),
                          "-o", str(tmp / "libpccl.so.2")],
                common + ["-shared", "-fPIC", str(tmp / "u2mm.cc"),
                          "-o", str(tmp / "libu2mm.so")],
                common + ["-shared", "-fPIC", str(tmp / "barex.cc"),
                          f"-L{tmp}", "-lu2mm", f"-Wl,-rpath,{tmp}",
                          "-o", str(tmp / "libbarex_fixture.so")],
                common + [str(tmp / "main.cc"), "-ldl", "-pthread",
                          "-o", str(tmp / "test")],
            ]
            for command in commands:
                result = subprocess.run(command, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
            env = dict(os.environ, LD_LIBRARY_PATH=str(tmp))
            for order in ("barex-first", "pccl-first"):
                with self.subTest(order=order):
                    result = subprocess.run([str(tmp / "test"), order], env=env,
                                            text=True, capture_output=True)
                    self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(os.sys.platform == "linux", "ELF/glibc loading contract")
    def test_pccl_nested_plugin_registers_with_the_query_runtime(self):
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            (tmp / "hggc_runtime.h").write_text(RUNTIME + RUNTIME_TEMPLATES)
            (tmp / "hggc.h").write_text(DRIVER)
            pccl = PCCL + "\n".join(
                f'extern "C" inline pcclResult_t {name}({args}) {{ return pcclStatus; }}'
                for name, args in PCCL_SIGNATURES.items()
                if name != "pcclCommInitRank"
            )
            pccl += '\nextern "C" pcclResult_t pcclCommInitRank(pcclComm_t *, int, pcclUniqueId, int);\n'
            (tmp / "pccl.h").write_text(pccl)
            (tmp / "adaptor.h").write_text(PROJECT)
            (tmp / "alloc.h").write_text('#include "adaptor.h"\n')
            (tmp / "comm.h").write_text("")
            (tmp / "runtime.cc").write_text(r"""
extern "C" int __hggcRegisterFunction() { return RUNTIME_VERSION; }
extern "C" int hggcFuncSetAttribute() { return RUNTIME_VERSION; }
extern "C" int fixtureLegacyRegister() { return RUNTIME_VERSION; }
""")
            # Both SDK runtimes use this symbol version. The process-global
            # native wrapper can still interpose their registration exports.
            (tmp / "runtime.map").write_text("libhggcrt1.so { global: *; };\n")
            (tmp / "wrapper.cc").write_text(r"""
extern "C" int fixtureLegacyRegister();
extern "C" int __hggcRegisterFunction() { return fixtureLegacyRegister(); }
extern "C" int fixtureWrapperLoaded() { return 1; }
""")
            names = list(PCCL_SIGNATURES) + [
                "pcclGetErrorString", "pcclGetLastError",
                "pcclCommGetAsyncError", "pcclAllReduce"]
            (tmp / "pccl.cc").write_text(
                '#include "pccl.h"\n#include <cstdlib>\n#include <cstdio>\n#include <dlfcn.h>\n'
                + "\n".join(f"auto volatile fixture_{name} = &{name};"
                            for name in names) + r"""
extern "C" int hggcFuncSetAttribute();
static const char *setting(const char *name, const char *compat) {
  const char *value = getenv(name);
  return value != nullptr ? value : getenv(compat);
}
extern "C" pcclResult_t pcclCommInitRank(pcclComm_t *comm, int, pcclUniqueId, int) {
  *comm = reinterpret_cast<pcclComm_t>(1);
  const char *enabled = setting("PCCL_ENABLE_EXT_KERNEL", "NCCL_ENABLE_EXT_KERNEL");
  if (enabled != nullptr && atoi(enabled) == 0) return pcclSuccess;
  if (setting("PCCL_ALGO", "NCCL_ALGO") != nullptr ||
      setting("PCCL_PROTO", "NCCL_PROTO") != nullptr) return pcclSuccess;
  const char *name = setting("PCCL_EXT_KERNEL_PLUGIN", "NCCL_EXT_KERNEL_PLUGIN");
  if (name == nullptr || *name == '\0') name = "libpccl-ext-kernel.so";
  // Match the vendor's second-level dlopen, without DEEPBIND.
  void *plugin = dlopen(name, RTLD_NOW | RTLD_LOCAL);
  if (plugin == nullptr) return pcclSuccess; // optional plugin
  auto registered = reinterpret_cast<int (*)()>(dlsym(plugin, "fixtureRegisteredRuntime"));
  if (registered == nullptr) return pcclInternalError;
  const int registration = registered();
  const int query = hggcFuncSetAttribute();
  fprintf(stderr, "registered=%d queried=%d\n", registration, query);
  dlclose(plugin);
  return registration == query ? pcclSuccess : pcclInternalError;
}
""")
            (tmp / "plugin.cc").write_text(r"""
extern "C" int __hggcRegisterFunction();
static int registeredRuntime;
__attribute__((constructor)) static void registerKernel() {
  registeredRuntime = __hggcRegisterFunction();
}
extern "C" int fixtureRegisteredRuntime() { return registeredRuntime; }
""")
            utils = (ROOT / "flagcx/service/utils.cc").read_text()
            begin = utils.index("void *flagcxOpenLib(")
            end = utils.index("\n}\n", begin) + 3
            main = '#include <cassert>\n#include <cerrno>\n#include <cstring>\n#include <dlfcn.h>\n'
            main += utils[begin:end]
            main += '#include "' + str(ROOT / 'flagcx/adaptor/ccl/ppu_pccl_adaptor.cc') + '"\n'
            main += r"""
extern "C" int fixtureWrapperLoaded();
int main(int argc, char **argv) {
  assert(argc == 2 && fixtureWrapperLoaded() == 1);
  pcclUniqueId id{};
  if (strcmp(argv[1], "ordinary") == 0) {
    void *core = dlopen("libpccl.so.2", RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND);
    assert(core != nullptr);
    auto init = reinterpret_cast<decltype(&pcclCommInitRank)>(dlsym(core, "pcclCommInitRank"));
    pcclComm_t comm = nullptr;
    // Reproduce the split before applying the adaptor's plugin preload.
    assert(init(&comm, 4, id, 0) == pcclInternalError);
    return 0;
  }
  if (strcmp(argv[1], "prebound") == 0) {
    assert(dlopen("libpccl.so.2", RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND) != nullptr);
    assert(dlopen("libpccl-ext-kernel.so", RTLD_NOW | RTLD_LOCAL) != nullptr);
    flagcxInnerComm_t comm = nullptr;
    // An earlier ordinary load cannot be rebound. Preserve the native error.
    assert(ppuPcclAdaptorCommInitRank(&comm, 4,
        reinterpret_cast<flagcxInnerUniqueId_t>(&id), 0, nullptr) == flagcxInternalError);
    free(comm);
    return 0;
  }
  for (int i = 0; i < 3; ++i) {
    flagcxInnerComm_t comm = nullptr;
    assert(ppuPcclAdaptorCommInitRank(&comm, 4,
        reinterpret_cast<flagcxInnerUniqueId_t>(&id), 0, nullptr) == flagcxSuccess);
    assert(ppuPcclAdaptorCommDestroy(comm) == flagcxSuccess);
    void *plugin = dlopen("libpccl-ext-kernel.so", RTLD_NOW | RTLD_NOLOAD);
    if (strcmp(argv[1], "optional") == 0) {
      assert(plugin == nullptr);
    } else {
      // Our lifetime reference outlives the vendor's per-communicator one.
      assert(plugin != nullptr);
      auto registered = reinterpret_cast<int (*)()>(dlsym(plugin, "fixtureRegisteredRuntime"));
      assert(registered != nullptr && registered() == 13);
      dlclose(plugin);
    }
  }
}
"""
            (tmp / "main.cc").write_text(main)
            common = [CXX, "-std=c++11", "-DUSE_PPU_ADAPTOR", f"-I{tmp}",
                      f"-I{INCLUDE}", f"-I{ROOT / 'flagcx/include'}",
                      f"-I{ROOT / 'flagcx/service/include'}"]
            shared = ["-shared", "-fPIC", f"-L{tmp}", f"-Wl,-rpath,{tmp}"]
            commands = [
                common + shared + [f"-DRUNTIME_VERSION={version}",
                    str(tmp / "runtime.cc"),
                    f"-Wl,--version-script={tmp / 'runtime.map'}",
                    f"-Wl,-soname,libhggcrt.{version}.so",
                    "-o", str(tmp / f"libhggcrt.{version}.so")]
                for version in (12, 13)
            ]
            commands += [
                common + shared + [str(tmp / "wrapper.cc"), "-l:libhggcrt.12.so",
                    "-o", str(tmp / "libwrapper.so")],
                common + shared + [str(tmp / "pccl.cc"), "-l:libhggcrt.13.so",
                    "-ldl", "-Wl,-soname,libpccl.so.2",
                    "-o", str(tmp / "libpccl.so.2")],
                common + shared + [str(tmp / "plugin.cc"), "-Wl,--no-as-needed",
                    "-l:libpccl.so.2", "-l:libhggcrt.13.so",
                    "-Wl,-soname,libpccl-ext-kernel.so",
                    "-o", str(tmp / "libpccl-ext-kernel.so")],
                common + [str(tmp / "main.cc"), f"-L{tmp}", "-lwrapper",
                    f"-Wl,-rpath,{tmp}", "-ldl", "-pthread",
                    "-o", str(tmp / "test")],
            ]
            for command in commands:
                result = subprocess.run(command, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
            # Each mode needs a fresh process: existing ELF relocations cannot
            # be repaired by reopening an already bound library.
            cases = [
                ("ordinary", {}),
                ("prebound", {"PCCL_ENABLE_EXT_KERNEL": "1"}),
                ("optional", {}),
                ("fixed", {"PCCL_ENABLE_EXT_KERNEL": "1"}),
                ("fixed", {"NCCL_ENABLE_EXT_KERNEL": "1"}),
                ("fixed", {"PCCL_ENABLE_EXT_KERNEL": "1",
                           "PCCL_EXT_KERNEL_PLUGIN": str(tmp / "libpccl-ext-kernel.so")}),
                ("fixed", {"PCCL_ENABLE_EXT_KERNEL": "1",
                           "NCCL_EXT_KERNEL_PLUGIN": str(tmp / "libpccl-ext-kernel.so")}),
                ("fixed", {"PCCL_ENABLE_EXT_KERNEL": "1",
                           "PCCL_EXT_KERNEL_PLUGIN": str(tmp / "libpccl-ext-kernel.so"),
                           "NCCL_EXT_KERNEL_PLUGIN": str(tmp / "missing.so")}),
                ("optional", {"PCCL_ENABLE_EXT_KERNEL": "0"}),
                ("optional", {"PCCL_ENABLE_EXT_KERNEL": "0", "NCCL_ENABLE_EXT_KERNEL": "1"}),
                ("optional", {"NCCL_ENABLE_EXT_KERNEL": "0"}),
                ("optional", {"PCCL_ENABLE_EXT_KERNEL": "1",
                              "PCCL_EXT_KERNEL_PLUGIN": str(tmp / "missing.so")}),
                ("optional", {"PCCL_ENABLE_EXT_KERNEL": "1",
                              "PCCL_EXT_KERNEL_PLUGIN": "STATIC_PLUGIN"}),
                ("optional", {"PCCL_ENABLE_EXT_KERNEL": "1", "PCCL_ALGO": "Ring"}),
                ("optional", {"PCCL_ENABLE_EXT_KERNEL": "1", "NCCL_PROTO": "Simple"}),
            ]
            for mode, settings in cases:
                with self.subTest(mode=mode, settings=settings):
                    env = {key: value for key, value in os.environ.items()
                           if key not in ("PCCL_EXT_KERNEL_PLUGIN", "NCCL_EXT_KERNEL_PLUGIN",
                                          "PCCL_ENABLE_EXT_KERNEL", "NCCL_ENABLE_EXT_KERNEL",
                                          "PCCL_ALGO", "NCCL_ALGO", "PCCL_PROTO", "NCCL_PROTO")}
                    env.update(LD_LIBRARY_PATH=str(tmp), **settings)
                    result = subprocess.run([str(tmp / "test"), mode], env=env,
                                            text=True, capture_output=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    if mode == "ordinary":
                        self.assertIn("registered=12 queried=13", result.stderr)
                    elif mode == "prebound":
                        self.assertIn("was already loaded", result.stderr)
                        self.assertIn("registered=12 queried=13", result.stderr)
                    elif mode == "fixed":
                        self.assertEqual(result.stderr.count("registered=13 queried=13"), 3)

    def test_memcpy_dispatch_preserves_kind_stream_and_native_errors(self):
        production = (ROOT / "flagcx/adaptor/device/ppu_adaptor.cc").read_text()
        start = production.index("flagcxResult_t ppuAdaptorDeviceMemcpy(")
        end = production.index("flagcxResult_t ppuAdaptorDeviceMemset(", start)
        source = '#include "ppu_adaptor.h"\n#include "adaptor.h"\n' + production[start:end]
        self.compile_and_run(source + r"""
int main() {
  flagcxStream stream{reinterpret_cast<hggcStream_t>(4)};
  const flagcxMemcpyType_t types[] = {flagcxMemcpyHostToDevice, flagcxMemcpyDeviceToHost,
                                     flagcxMemcpyDeviceToDevice};
  const hggcMemcpyKind expected[] = {hggcMemcpyHostToDevice, hggcMemcpyDeviceToHost,
                                    hggcMemcpyDeviceToDevice};
  for (int i = 0; i < 3; i++) {
    assert(ppuAdaptorDeviceMemcpy(nullptr, nullptr, 64, types[i], nullptr, nullptr) == flagcxSuccess);
    assert(seenMemcpyKind == expected[i] && seenMemcpyStream == nullptr);
    assert(ppuAdaptorDeviceMemcpy(nullptr, nullptr, 64, types[i], &stream, nullptr) == flagcxSuccess);
    assert(seenMemcpyKind == expected[i] && seenMemcpyStream == stream.base);
  }
  assert(memcpyCalls == 6);
  assert(ppuAdaptorDeviceMemcpy(nullptr, nullptr, 64, (flagcxMemcpyType_t)-1,
                                  &stream, nullptr) == flagcxInvalidArgument);
  assert(memcpyCalls == 6);
  memcpyStatus = hggcErrorUnknown;
  assert(ppuAdaptorDeviceMemcpy(nullptr, nullptr, 64, flagcxMemcpyHostToDevice,
                                  &stream, nullptr) == flagcxUnhandledDeviceError);
}
""")

    def test_async_allocator_uses_current_pool_and_preserves_stream_and_errors(self):
        source = (ROOT / "flagcx/adaptor/device/ppu_adaptor.cc").read_text()
        start = source.index("flagcxResult_t ppuAdaptorDeviceMalloc(")
        end = source.index("flagcxResult_t ppuAdaptorDeviceFree(", start)
        source = '#include "ppu_adaptor.h"\n#include "adaptor.h"\n' + source[start:end]
        self.compile_and_run(source + r"""
int main() {
  void *ptr = nullptr;
  flagcxStream stream{reinterpret_cast<hggcStream_t>(4)};
  assert(ppuAdaptorDeviceMalloc(&ptr, 64, flagcxMemDevice, &stream) == flagcxSuccess);
  assert(mallocCalls == 1 && poolMallocCalls == 0 && seenStream == stream.base);
  mallocStatus = hggcErrorUnknown;
  assert(ppuAdaptorDeviceMalloc(&ptr, 64, flagcxMemDevice, &stream) == flagcxUnhandledDeviceError);
  assert(mallocCalls == 2 && poolMallocCalls == 0 && seenStream == stream.base);
  assert(hggcResultToFlagcx(hggcErrorNotReady) == flagcxInProgress);
  assert(hggcDriverResultToFlagcx(HGGC_ERROR_NOT_SUPPORTED) == flagcxNotSupported);
}
""")

    def test_legacy_accl_pointer_classification_uses_native_runtime(self):
        source = (ROOT / "flagcx/core/flagcx_p2p_accl.cc").read_text()
        source = source[source.index("bool classifyPtr("):source.index("class AcclNullCb")]
        for modern in (False, True):
            with self.subTest(modern=modern):
                prelude = f"#define FLAGCX_HGGC_HAS_POINTER_TYPE {int(modern)}\n"
                prelude += '#include <hggc_runtime.h>\nenum device_type { CPU, GPU };\n'
                self.compile_and_run(prelude + source + r"""
int main() {
  device_type kind = CPU;
  int ordinal = -1;
  assert(classifyPtr(nullptr, &kind, &ordinal));
  assert(kind == GPU && ordinal == 3);
  pointerStatus = hggcErrorUnknown;
  assert(classifyPtr(nullptr, &kind, &ordinal));
  assert(kind == CPU && ordinal == 0);
}
""")

    def test_barex_endpoint_first_use_is_serialized_and_retryable(self):
        adaptor = (ROOT / "flagcx/adaptor/net/barex_adaptor.cc").read_text()
        endpoint = adaptor[adaptor.index("// The SDK factories take an output reference"):
                           adaptor.index("static flagcxResult_t barexInit()")]
        self.compile_and_run(r"""
#include "flagcx.h"
#include <atomic>
#include <mutex>
#include <thread>
#include <unistd.h>
#include <vector>
#define WARN(...)
#define INFO(...)
namespace accl { namespace barex { enum { BAREX_SUCCESS, TIMER_3S }; } }
using ContextConfig = int;
struct XConfigUtil { static int DefaultContextConfig() { return 0; } };
struct XDevice {};
struct XThreadpool {};
struct BarexRuntime;
struct BarexNetCallback { BarexNetCallback(BarexRuntime *) {} };
static std::atomic<int> live{0}, starts{0};
static int failures = 0;
struct Resource {
  int phase = 0;
  Resource() { ++live; }
  void Shutdown() { assert(phase++ == 0); }
  void WaitStop() { assert(phase++ == 1); }
  ~Resource() { assert(phase == 2); --live; }
};
struct XContext : Resource {
  static int NewInstance(XContext *&out, int, BarexNetCallback *cb, XDevice *,
                         void *, XThreadpool *) {
    delete cb;
    out = new XContext;
    return 0;
  }
  int Start() { ++starts; return 0; }
};
struct XConnector : Resource {
  static int NewInstance(XConnector *&out, int, int, std::vector<XContext *>) {
    out = new XConnector;
    return 0;
  }
};
struct XListener : Resource {
  static int NewInstance(XListener *&out, int, int, int, std::vector<XContext *>) {
    out = new XListener;
    return 0;
  }
  int Listen() { return failures > 0 ? failures-- : 0; }
};
struct BarexRuntime {
  std::mutex endpointMu[4];
  std::vector<XDevice *> devs = std::vector<XDevice *>(4);
  void *mempool = nullptr;
  XThreadpool *tpServer = nullptr, *tpClient = nullptr;
  XContext *serverCtxs[4]{}, *clientCtxs[4]{};
  XConnector *connectors[4]{};
  XListener *listeners[4]{};
  int barexPorts[4]{};
};
""" + endpoint + r"""
int main() {
  BarexRuntime runtime;
  assert(barexEnsureEndpoint(&runtime, 4) == flagcxInvalidArgument);
  failures = 32;
  assert(barexEnsureEndpoint(&runtime, 3) == flagcxInternalError);
  assert(!live && !runtime.listeners[3] && !runtime.serverCtxs[3]);
  failures = 1;
  std::vector<std::thread> callers;
  for (int i = 0; i < 16; ++i)
    callers.emplace_back([&] {
      assert(barexEnsureEndpoint(&runtime, 3) == flagcxSuccess);
      assert(runtime.listeners[3] && runtime.connectors[3]);
      assert(runtime.barexPorts[3] == 19000 + getpid() % 4096 + 3 * 96 + 3);
    });
  for (auto &thread : callers) thread.join();
  assert(starts == 4 && live == 4);
  assert(!runtime.listeners[0] && !runtime.listeners[1] && !runtime.listeners[2]);
  {
    BarexStaged<XContext> server, client;
    BarexStaged<XConnector> connector;
    BarexStaged<XListener> listener;
    server.ptr = runtime.serverCtxs[3];
    client.ptr = runtime.clientCtxs[3];
    connector.ptr = runtime.connectors[3];
    listener.ptr = runtime.listeners[3];
  }
  assert(!live);
}
""")

    def test_barex_mr_cleanup_isolates_throwing_segments(self):
        adaptor = (ROOT / "flagcx/adaptor/net/barex_adaptor.cc").read_text()
        shared = (ROOT / "flagcx/core/flagcx_p2p_shared.cc").read_text()
        mr = adaptor[adaptor.index("struct BarexMr {"):adaptor.index("struct BarexComm {")]
        registry = adaptor[adaptor.index("static flagcxResult_t barexReleaseMr("):
                           adaptor.index("// Keep a rejected CTS")]
        engine = shared[shared.index("static void releaseEngineMrHandle("):
                        shared.index("static void traceP2pAddressRange(",
                                     shared.index("static void releaseEngineMrHandle("))]
        self.compile_and_run(r"""
#include "flagcx.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <vector>
#define USE_ACCL_BAREX 1
#define WARN(...)
#define FLAGCXCHECK(call) do { auto rc = (call); if (rc != flagcxSuccess) return rc; } while (0)
constexpr int FLAGCX_PTR_HOST = 1, FLAGCX_PTR_CUDA = 2, FLAGCX_NET_MR_FLAG_NONE = 0;
constexpr int kMaxNics = 1, FLAGCX_NET_MAX_MR_KEYS = 1;
struct flagcxNetMrInfo { uint32_t nKeys, lkeys[1], rkeys[1]; };
namespace accl { namespace barex {
enum device_type { CPU, GPU };
constexpr int BAREX_SUCCESS = 0;
} }
using BarexResult = int;
struct Key { int lkey, rkey; };
struct memp_t { std::map<int, Key *> mrs; };
struct Device { flagcxResult_t (*getDevice)(int *); };
static Device *deviceAdaptor;
static flagcxResult_t barexResult(int) { return flagcxSystemError; }
static int flagcxParamBarexMaxMrBytes() { return 4; }
""" + mr + r"""
struct Pool {
  Key key{1, 2};
  bool noKeys = false;
  int failure = 0, attempts = 0;
  int RegUserMr(memp_t &m, void *, size_t, int, int) {
    if (!noKeys) m.mrs[0] = &key;
    return 0;
  }
  int DeregUserMr(void *, int) {
    ++attempts;
    int mode = failure;
    failure = 0;
    if (mode == 2) throw std::bad_alloc();
    return mode;
  }
};
struct BarexRuntime {
  std::mutex mu;
  Pool *mempool;
  std::map<uintptr_t, BarexMr *> mrByBase;
};
static BarexRuntime *gBarexRuntime;
static flagcxResult_t barexRuntimeStart(BarexRuntime **r) {
  *r = gBarexRuntime;
  return flagcxSuccess;
}
static flagcxResult_t flagcxBarexRuntimeDrainDeferredMrs();
""" + registry + r"""
static flagcxResult_t flagcxBarexRuntimeDrainDeferredMrs() {
  return barexDrainDeferredMrs(gBarexRuntime);
}
static flagcxResult_t flagcxBarexRuntimeDeferMr(void *mr) {
  return barexDeferMr(gBarexRuntime, mr);
}
struct flagcxP2pMrSegment {
  uintptr_t base;
  size_t size;
  void *adaptorMr = nullptr;
  flagcxNetMrInfo keys;
};
struct flagcxP2pMrRecord {
  uintptr_t base;
  size_t size;
  std::vector<flagcxP2pMrSegment> segments;
};
struct flagcxNetAdaptor {
  decltype(&barexRegMr) regMr = barexRegMr;
  decltype(&barexDeregMr) deregMr = barexDeregMr;
  decltype(&barexGetMrInfo) getMrInfo = barexGetMrInfo;
};
struct FlagcxP2pEngine { flagcxNetAdaptor *adaptor; bool isBarex; };
static size_t flagcxBarexRuntimeMrSegmentSize(int) { return 4; }
static void flagcxIbEngineDeregMr(void *) { throw std::bad_alloc(); }
static flagcxResult_t flagcxIbEngineRegMr(int, void *, size_t, int, int, void **) { abort(); }
static flagcxResult_t flagcxP2pMrRecordValidate(flagcxP2pMrRecord *) {
  return flagcxInternalError; // Force rollback after registering both segments.
}
""" + engine + r"""
int main() {
  Pool pool;
  BarexRuntime rt;
  rt.mempool = &pool;
  gBarexRuntime = &rt;
  flagcxNetAdaptor adaptor;
  FlagcxP2pEngine engine{&adaptor, true};
  std::shared_ptr<flagcxP2pMrRecord> record;
  char data[20]{};
  pool.failure = 2;
  assert(registerEngineMr(&engine, 0, (uintptr_t)data, 8, FLAGCX_PTR_HOST,
                          &record) == flagcxInternalError);
  assert(!record && pool.attempts == 2 && rt.mrByBase.size() == 1);
  auto *mr = rt.mrByBase.at((uintptr_t)(data + 4));
  assert(mr->state == BarexMr::quarantined);
  flagcxNetMrInfo keys;
  assert(barexGetMrInfo(mr, &keys) == flagcxInternalError);
  assert(barexDeregMr(nullptr, mr) == flagcxInvalidArgument);
  assert(barexDeferMr(&rt, mr) == flagcxInvalidArgument);
  void *handle = nullptr;
  auto reg = [&](int offset) {
    return barexRegMr(nullptr, data + offset, 4, FLAGCX_PTR_HOST, 0, &handle);
  };
  assert(reg(3) == flagcxInternalError && !handle && pool.attempts == 2);
  // A returned failure leaves ownership with the caller until explicit deferral.
  assert(reg(8) == flagcxSuccess);
  pool.failure = 1;
  assert(barexDeregMr(nullptr, handle) == flagcxSystemError);
  assert(barexDrainDeferredMrs(&rt) == flagcxSuccess && pool.attempts == 3);
  assert(barexDeferMr(&rt, handle) == flagcxSuccess);
  pool.failure = 2;
  assert(barexDrainDeferredMrs(&rt) == flagcxSystemError && pool.attempts == 4);
  assert(barexDrainDeferredMrs(&rt) == flagcxSuccess && pool.attempts == 4);
  pool.noKeys = true;
  pool.failure = 1;
  assert(reg(12) == flagcxInternalError && !handle);
  assert(barexDrainDeferredMrs(&rt) == flagcxSuccess && pool.attempts == 6);
  pool.failure = 2;
  assert(reg(16) == flagcxInternalError && !handle);
  assert(barexDrainDeferredMrs(&rt) == flagcxSuccess && pool.attempts == 7);
  assert(rt.mrByBase.size() == 3);
  for (auto pair : rt.mrByBase) {
    assert(pair.second->state == BarexMr::quarantined);
    delete pair.second;
  }
  releaseEngineMrHandle(&adaptor, false, data);
}
""")

    def test_barex_close_waits_for_submission_and_last_callback(self):
        self.compile_and_run(self.barex_request_source() + r"""
int main() {
  for (int i = 0; i < 100; ++i) {
    auto *comm = new BarexComm;
    std::atomic<int> phase{0};
    std::thread closer;
    {
      flagcxBarexSubmission submission(comm);
      assert(submission.result == flagcxSuccess);
      assert(comm->beginCallback() && comm->beginCallback());
      closer = std::thread([&] {
        comm->beginClose();
        phase.store(1);
        comm->waitCallbacks();
        delete comm;
        phase.store(2);
      });
      while (comm->state.load() != BAREX_COMM_CLOSING)
        std::this_thread::yield();
      assert(!comm->beginCallback());
      assert(flagcxBarexSubmission(comm).result != flagcxSuccess);
      comm->endCallback();
      assert(phase.load() == 0);
    }
    while (!phase.load())
      std::this_thread::yield();
    assert(phase.load() == 1);
    comm->endCallback();
    closer.join();
    assert(phase.load() == 2);
  }
}
""")

    def test_barex_accept_retains_channel_before_publication(self):
        adaptor = (ROOT / "flagcx/adaptor/net/barex_adaptor.cc").read_text()
        accept = production_function(adaptor, "barexAccept")
        self.compile_and_run(r"""
#include "flagcx.h"
#include <algorithm>
#include <map>
#include <memory>
#include <mutex>
#include <vector>
#define INFO(...)
#define WARN(...)
struct XChannel {
  int destroyed = 0;
  void Destroy() { assert(++destroyed == 1); }
};
struct BarexRuntime;
struct BarexComm {
  BarexRuntime *runtime;
  uint64_t commId;
  std::vector<XChannel *> channels;
  XChannel *channel;
  bool isSend = false;
  std::shared_ptr<XChannel> recvChannel;
};
struct BarexListenComm { BarexRuntime *runtime; uint64_t commId; int dev; };
struct PendingAccept {
  std::vector<XChannel *> channels;
  flagcxResult_t firstError = flagcxSuccess;
};
struct Bindings : std::map<XChannel *, BarexComm *> {
  bool failSecond = false;
  std::pair<iterator, bool> emplace(XChannel *lane, BarexComm *comm) {
    if (failSecond && size() == 1) throw std::bad_alloc();
    return insert({lane, comm});
  }
};
struct Context {
  int mode;
  std::shared_ptr<XChannel> holder;
  Bindings *bindings;
  bool GetSharedChannel(std::shared_ptr<XChannel> &out, XChannel *lane) {
    assert(bindings->empty() && lane == holder.get());
    if (mode == 1) return false;
    if (mode == 2) throw std::bad_alloc();
    if (mode != 3) out = holder;
    return true;
  }
};
struct BarexRuntime {
  std::mutex mu;
  std::map<uint64_t, PendingAccept> pendingAccepts;
  Bindings channelComm;
  std::vector<Context *> serverCtxs;
};
""" + accept + r"""
int main() {
  for (int failure = 1; failure <= 4; ++failure) {
    BarexRuntime runtime;
    BarexListenComm listener{&runtime, 17, 0};
    Context ctx{failure, std::make_shared<XChannel>(), &runtime.channelComm};
    runtime.serverCtxs.push_back(&ctx);
    runtime.channelComm.failSecond = failure == 4;
    auto &lanes = runtime.pendingAccepts[17].channels;
    XChannel second;
    lanes = {ctx.holder.get(), &second};
    void *out = &runtime;
    assert(barexAccept(&listener, &out) == flagcxSystemError && !out);
    assert(ctx.holder->destroyed == 1 && second.destroyed == 1);
    assert(runtime.channelComm.empty() && ctx.holder.use_count() == 1);
    assert(lanes.size() == 2 && !lanes[0] && !lanes[1]);

    // Retry on the same listener with new lanes. A partial set stays pending.
    ctx.mode = 0;
    ctx.holder = std::make_shared<XChannel>();
    runtime.channelComm.failSecond = false;
    XChannel next;
    lanes[0] = ctx.holder.get();
    assert(barexAccept(&listener, &out) == flagcxSuccess && !out);
    lanes[1] = &next;
    assert(barexAccept(&listener, &out) == flagcxSuccess && out);
    std::unique_ptr<BarexComm> comm(static_cast<BarexComm *>(out));
    assert(comm->recvChannel == ctx.holder && runtime.channelComm.size() == 2);
    assert(runtime.channelComm.at(ctx.holder.get()) == comm.get());
    assert(runtime.channelComm.at(&next) == comm.get());
    assert(!ctx.holder->destroyed && !next.destroyed);
    runtime.channelComm.clear();
  }
}
""")

    def barex_request_source(self):
        adaptor = (ROOT / "flagcx/adaptor/net/barex_adaptor.cc").read_text()
        states = adaptor[adaptor.index("enum BarexReqState"):adaptor.index("/* MR registry")]
        comm = adaptor[adaptor.index("struct BarexComm {"):adaptor.index("struct BarexListenComm {")]
        submit = adaptor[adaptor.index("static void barexCompleteRequest("):
                         adaptor.index("class BarexNetCallback :")]
        cts = adaptor[adaptor.index("struct flagcxBarexCtsGuard {"):
                      adaptor.index("static flagcxResult_t barexIrecv(")]
        wire = adaptor[adaptor.index("struct BarexCtsMsg {"):adaptor.index("/* Listen handle")]
        recv = adaptor[adaptor.index("static flagcxResult_t barexIrecv("):
                       adaptor.index("/* Transitional PPU compatibility")]
        poll = (production_function(adaptor, "barexTestImpl")
                + production_function(adaptor, "barexTest")
                + "\nnamespace barexnet { using ::barexTestImpl; }\n"
                + production_function(adaptor, "flagcxBarexRuntimeP2pTest"))
        close = (production_function(adaptor, "barexProgressSendClose")
                 + production_function(adaptor, "barexProgressP2pDrain")
                 + production_function(adaptor, "barexCloseComm"))
        immediate = adaptor[adaptor.index("  void OnImmRecvCall("):
                            adaptor.index("private:", adaptor.index("  void OnImmRecvCall("))]
        return (r"""
#include "flagcx.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <vector>
#include <cstring>
#include <thread>
#define WARN(...)
constexpr uintptr_t kCompletedRequest = 1;
constexpr uint32_t kImmSlotMask = 0x00FFFFFFu;
constexpr int BAREX_MSG_CTS = 1;
constexpr int kMaxNics = 8;
""" + wire + r"""
struct x_msg_header {};
struct memp_t { char *buf; size_t buf_len; };
struct BarexMr { memp_t mem; uint32_t nKeys, rkeys[kMaxNics]; };
#include "barex_runtime.h"
constexpr int kMaxRequests = 2;
namespace accl { namespace barex { enum { CPU, BAREX_SUCCESS, BAREX_ERR_CHANNEL_STAT }; } }
struct Pool {
  int released = 0;
  int failure = 0;
  char bytes[2][sizeof(BarexCtsMsg)];
  int allocated = 0;
  int releases[2] = {};
  int AllocBuffer(memp_t &m, size_t n, int, int, int) {
    assert(n == sizeof(bytes[0]) && allocated < 2);
    m.buf = bytes[allocated++];
    return accl::barex::BAREX_SUCCESS;
  }
  int ReleaseBuffer(char *buf, int) {
    const int i = buf == bytes[0] ? 0 : 1;
    assert(buf == bytes[i]);
    ++released;
    if (++releases[i] > 1 || failure == 2) throw std::bad_alloc();
    return failure ? -1 : accl::barex::BAREX_SUCCESS;
  }
};
struct BarexRuntime {
  Pool *mempool;
  std::vector<struct Connector *> connectors;
  std::mutex mu;
  std::map<struct XChannel *, struct BarexComm *> channelComm;
  explicit BarexRuntime(Pool *p) : mempool(p) {}
};
using Status = flagcxResult_t;
using DoneCallback = std::function<void(Status)>;
static bool throwStatus, throwDead, throwIdle;
static std::atomic<bool> channelDead{false}, checkedLane{false}, busy{false};
static int destroyed;
static flagcxResult_t barexStatus(Status &s) {
  if (throwStatus) throw std::bad_alloc();
  return s;
}
static flagcxResult_t barexResult(flagcxResult_t r) { return r; }
struct XChannel {
  int mode;
  DoneCallback late;
  bool throwAfterRetain;
  bool NoInflightWorkRequest() {
    assert(!destroyed);
    if (throwIdle) throw flagcxSystemError;
    return !busy;
  }
  int Destroy() {
    assert(++destroyed == 1);
    return accl::barex::BAREX_SUCCESS;
  }
  bool IsDead() {
    assert(!destroyed);
    if (throwDead) throw flagcxSystemError;
    const bool dead = channelDead.load();
    checkedLane = true;
    return dead;
  }
  int GetPeerNicId() { return 0; }
  Status WriteSingle(memp_t, uint64_t, uint32_t, bool, uint32_t,
                     DoneCallback done, bool, uint64_t) {
    if (mode == 1) return flagcxInProgress;
    if (mode == 3) late = done;
    else done(flagcxSuccess);
    if (throwAfterRetain) throw std::bad_alloc();
    return flagcxSuccess;
  }
  Status ReadSingle(memp_t, uint64_t, uint32_t, DoneCallback done, bool, uint64_t) {
    late = done;
    if (throwAfterRetain) throw std::bad_alloc();
    return flagcxSuccess;
  }
  int GetLocalNicId() { return 0; }
  Status Send(memp_t, bool autoRelease, x_msg_header, DoneCallback done, bool) {
    assert(!autoRelease);
    if (mode == 7) return flagcxRemoteError;
    if (mode == 0) throw std::bad_alloc();
    if (mode == 1) return flagcxInProgress;
    if (mode == 5 || mode == 6) {
      done(flagcxSuccess);
      if (mode == 6) throw std::bad_alloc();
      return flagcxRemoteError;
    }
    if (mode == 2) done(flagcxSuccess);
    else late = done;
    if (mode == 4) throw std::bad_alloc();
    return flagcxSuccess;
  }
};
struct Connector {
  std::function<int(XChannel *)> close;
  int CloseAndDeleteChannel(XChannel *ch) { return close(ch); }
};
static void barexCloseConnectorChannels(BarexRuntime *, int,
                                        const std::vector<XChannel *> &channels) {
  for (auto *ch : channels) assert(!ch);
}
""" + states + comm + submit + cts + recv + poll + close + r"""
struct Callback {
  BarexRuntime *runtime_;
""" + immediate.replace(" override", "") + r"""
};
""")

    def test_barex_inline_success_then_submit_failure(self):
        self.compile_and_run(self.barex_request_source() + r"""
int main() {
  for (int mode : {5, 6}) {
    const auto error = mode == 5 ? flagcxRemoteError : flagcxSystemError;
    BarexComm data;
    data.isSend = true;
    XChannel lane{mode, {}};
    auto req = data.allocRequest();
    {
      flagcxBarexSubmission submission(&data);
      assert(barexSubmitSingle(req, &lane, [&](DoneCallback cb) {
        cb(flagcxSuccess);
        cb(flagcxSuccess);
        if (mode == 6) throw std::bad_alloc();
        return flagcxRemoteError;
      }) == flagcxSuccess);
    }
    int done = 0;
    assert(data.submissionStatus() == error && !data.activeCallbacks);
    assert(barexTest(req, &done, nullptr) == error && done);

    Pool pool;
    BarexRuntime runtime(&pool);
    BarexComm recv;
    auto holder = std::make_shared<XChannel>(XChannel{mode, {}});
    recv.runtime = &runtime;
    recv.channel = holder.get();
    recv.recvChannel = holder;
    recv.channels.push_back(holder.get());
    runtime.channelComm[holder.get()] = &recv;
    BarexMr mr{};
    void *handle = &mr, *buf = &mr, *request = nullptr;
    size_t size = 1;
    assert(barexIrecv(&recv, 1, &buf, &size, nullptr, &handle, nullptr,
                      &request) == flagcxSuccess && request);
    assert(recv.submissionStatus() == error && !recv.activeCallbacks);
    assert(barexTest(request, &done, nullptr) == flagcxSuccess && !done);
    // A peer may have seen CTS. Keep the slot until channel retirement.
    assert(destroyed == 1);
    holder.reset();
    assert(barexTest(request, &done, nullptr) == error && done);
    assert(pool.released == 1);
    destroyed = 0;
  }
}
""")

    def test_barex_retained_callback_after_uncertain_data_submit(self):
        self.compile_and_run(self.barex_request_source() + r"""
int main() {
  for (int round = 0; round < 64; ++round) {
    auto *comm = new BarexComm;
    comm->isSend = true;
    XChannel lane{0, {}};
    auto *req = comm->allocRequest();
    int done = 0;
    checkedLane = false;
    {
      flagcxBarexSubmission submission(comm);
      assert(barexSubmitSingle(req, &lane, [&](DoneCallback cb) -> flagcxResult_t {
        lane.late = cb;
        throw std::bad_alloc();
      }) == flagcxSuccess);
      assert(comm->submissionStatus() == flagcxSystemError);
      assert(barexTest(req, &done, nullptr) == flagcxSuccess && !done);
      assert(!checkedLane && comm->activeCallbacks == 1);
    }
    busy = true;
    assert(barexTest(req, &done, nullptr) == flagcxSuccess && !done);
    assert(flagcxBarexRuntimeP2pTest(req, &done, nullptr) == flagcxSystemError);
    assert(!done && req->state == BAREX_REQ_PENDING && comm->activeCallbacks == 1);
    if (round == 0) {
      checkedLane = false;
      assert(barexCloseComm(comm) == flagcxInProgress && checkedLane);
      busy = false;
      assert(barexCloseComm(comm) == flagcxSuccess);
    } else {
      assert(barexTest(req, &done, nullptr) == flagcxSuccess && !done);
      busy = false;
      throwDead = true;
      assert(barexTest(req, &done, nullptr) == flagcxSuccess && !done);
      throwDead = false;
      std::thread callback;
      if (round > 1) callback = std::thread([&] { lane.late(flagcxSuccess); });
      auto result = barexTest(req, &done, nullptr);
      if (callback.joinable()) callback.join();
      if (!done && round > 1) result = barexTest(req, &done, nullptr);
      assert(done && result == flagcxSystemError);
      assert(!comm->activeCallbacks && comm->allocRequest() == req);
      lane.late(flagcxSuccess);
      assert(req->state == BAREX_REQ_PENDING);
      barexReleaseRequest(req);
      assert(barexCloseComm(comm) == flagcxSuccess);
    }
    lane.late(flagcxSuccess);
  }
}
""")

    @unittest.skipUnless(os.sys.platform == "linux", "ELF plugin lifetime")
    def test_barex_runtime_keeps_one_library_reference(self):
        adaptor = (ROOT / "flagcx/adaptor/net/barex_adaptor.cc").read_text()
        pin = production_function(adaptor, "barexPinRuntime")
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            (tmp / "plugin.cc").write_text(r"""
#include <dlfcn.h>
#include <sys/stat.h>
static int gBarexRuntime;
""" + pin + r"""
extern "C" bool start() {
  static const bool pinned = barexPinRuntime();
  return pinned;
}
""")
            (tmp / "loader.cc").write_text(r"""
#include <cassert>
#include <dlfcn.h>
int main() {
  auto open = [](int flags) { return dlopen("./plugin.so", flags | RTLD_NOW); };
  void *lib = open(0);
  assert(lib && !dlclose(lib) && !open(RTLD_NOLOAD));
  for (int i = 0; i < 8; ++i) {
    lib = open(0);
    assert(lib);
    auto start = reinterpret_cast<bool (*)()>(dlsym(lib, "start"));
    assert(start && start() && !dlclose(lib));
    lib = open(RTLD_NOLOAD);
    assert(lib && !dlclose(lib));
  }
}
""")
            subprocess.run([CXX, "-std=c++11", "-shared", "-fPIC", "plugin.cc",
                            "-ldl", "-o", "plugin.so"], cwd=tmp, check=True)
            subprocess.run([CXX, "-std=c++11", "loader.cc", "-ldl", "-o",
                            "loader"], cwd=tmp, check=True)
            subprocess.run(["./loader"], cwd=tmp, check=True, timeout=10)

    def test_barex_hello_releases_each_buffer_once(self):
        adaptor = (ROOT / "flagcx/adaptor/net/barex_adaptor.cc").read_text()
        state = adaptor[adaptor.index("struct BarexConnectState {"):
                        adaptor.index("struct PendingAccept {")]
        cleanup = adaptor[adaptor.index("static void barexCompleteHello("):
                          adaptor.index("static flagcxResult_t barexListen(")]
        connect = production_function(adaptor, "barexConnectImpl")
        progress = connect[connect.index("  auto *holder ="):]
        launch = connect[connect.index("    for (uint32_t lane = 0; lane < localChannelCount;"):
                         connect.index("    handle->state = BAREX_CONN_CONNECTING;")]
        wrapper = adaptor[adaptor.index("static flagcxResult_t barexConnect("):
                          adaptor.index("/* Non-blocking: ready once")]
        reset = production_function(adaptor, "barexResetConnect")
        self.compile_and_run(r"""
#include "barex_runtime.h"
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#define WARN(...)
#define INFO(...)
namespace accl { namespace barex { enum { CPU, BAREX_SUCCESS, BAREX_ERR_CHANNEL_STAT }; } }
using BarexResult = int;
struct Status { bool ok; bool IsOk() { return ok; } };
using DoneCallback = std::function<void(Status)>;
struct memp_t { char *buf; size_t buf_len; };
struct x_msg_header {};
enum { BAREX_MSG_HELLO, BAREX_COMM_CLOSING, BAREX_CONN_INIT,
       BAREX_CONN_CONNECTING, BAREX_CONN_HELLO };
struct BarexNetHandle { int state; uint64_t commId; void *connectState; };
struct BarexHelloMsg { uint32_t type, pad; uint64_t commId; };
struct Pool {
  int allocated = 0;
  std::atomic<int> released[3]{};
  char bytes[3][sizeof(BarexHelloMsg)];
  int AllocBuffer(memp_t &msg, size_t, int, int, int) {
    msg.buf = bytes[allocated++];
    return accl::barex::BAREX_SUCCESS;
  }
  int ReleaseBuffer(char *p, int) {
    int lane = p == bytes[0] ? 0 : p == bytes[1] ? 1 : 2;
    assert(p == bytes[lane] && ++released[lane] == 1);
    return accl::barex::BAREX_SUCCESS;
  }
};
enum Mode { reject, inlineOk, inlineFail, lateOk, lateFail, drop, dropAfterReset,
            afterDelete, partial, uncertain, race, closeThrows, inlineThenReject };
struct XChannel {
  Mode mode = inlineOk;
  DoneCallback late;
  std::atomic<bool> busy{true};
  std::atomic<int> attempts{0}, closed{0};
  int GetLocalNicId() { return 0; }
  int Send(memp_t, bool autoRelease, x_msg_header, DoneCallback done, bool) {
    assert(!autoRelease);
    if (mode == drop) return accl::barex::BAREX_SUCCESS;
    late = done;
    if (mode == uncertain) throw 1;
    if (mode == reject) return -1;
    if (mode == inlineThenReject) { done({true}); return -1; }
    if (mode <= inlineFail) done({mode == inlineOk});
    return accl::barex::BAREX_SUCCESS;
  }
};
struct Connector {
  int n = 0, mode = 0;
  XChannel lanes[2];
  std::function<void(XChannel *, Status)> retained;
  int Connect(std::string, int, std::function<void(XChannel *, Status)> done) {
    const int lane = n++;
    if (lane == 0 && mode == 2)
      retained = done;
    else if (lane == 1 && mode == 1)
      return accl::barex::BAREX_SUCCESS; // drop without invoking
    else
      done(&lanes[lane], {true});
    return lane == 1 && mode == 2 ? -1 : accl::barex::BAREX_SUCCESS;
  }
  int CloseAndDeleteChannel(XChannel *ch) {
    assert(!ch->closed);
    ++ch->attempts;
    if (ch->busy) return accl::barex::BAREX_ERR_CHANNEL_STAT;
    assert(++ch->closed == 1);
    if (ch->mode == closeThrows) throw 1;
    return accl::barex::BAREX_SUCCESS;
  }
};
struct BarexComm;
struct BarexRuntime;
""" + state + r"""
struct BarexRuntime {
  Pool *mempool;
  std::vector<Connector *> connectors;
  std::mutex mu;
  std::map<XChannel *, BarexComm *> channelComm;
  BarexHelloCleanup helloCleanup;
};
static bool failCommAllocation;
struct BarexComm {
  static void *operator new(size_t n) {
    if (failCommAllocation) throw std::bad_alloc();
    return ::operator new(n);
  }
  static void operator delete(void *p) { ::operator delete(p); }
  BarexRuntime *runtime;
  XChannel *channel;
  std::vector<XChannel *> channels;
  uint64_t commId;
  bool isSend;
  int connectorDev;
  std::atomic<int> state{0};
  void waitCallbacks() { assert(runtime->channelComm.empty()); }
};
static void barexCloseConnectorChannels(BarexRuntime *, int,
                                        const std::vector<XChannel *> &channels) {
  for (auto *ch : channels)
    if (ch) assert(!ch->attempts && ++ch->closed == 1);
}
""" + cleanup + reset + r"""
static flagcxResult_t progress(BarexRuntime *e, BarexNetHandle *handle,
                                void **sendComm) {
  int dev = 0;
""" + progress + r"""
static BarexRuntime *testRuntime;
static flagcxResult_t barexConnectImpl(int, void *h, void **out) {
  return progress(testRuntime, static_cast<BarexNetHandle *>(h), out);
}
""" + wrapper + r"""
template<class F> void waitUntil(F ready) {
  const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!ready()) {
    assert(std::chrono::steady_clock::now() < end);
    std::this_thread::yield();
  }
}
int main() {
  for (int mode : {0, 1, 2}) {
    Connector connector;
    connector.mode = mode;
    BarexRuntime runtime;
    testRuntime = &runtime;
    runtime.connectors.push_back(&connector);
    auto &cleanup = runtime.helloCleanup;
    cleanup.worker = std::thread(&BarexHelloCleanup::run, &cleanup);
    auto st = std::make_shared<BarexConnectState>();
    st->runtime = &runtime;
    st->connectorDev = 0;
    st->channelCount = 2;
    st->channels.resize(2);
    BarexNetHandle handle{BAREX_CONN_CONNECTING, 1,
                         new std::shared_ptr<BarexConnectState>(st)};
    const uint32_t localChannelCount = 2;
    auto *con = &connector;
    const char *ip = "127.0.0.1";
    const int port = 1;
""" + launch + r"""
    void *out = nullptr;
    failCommAllocation = mode == 0;
    const auto rc = barexConnect(0, &handle, &out);
    failCommAllocation = false;
    if (mode == 2) {
      // Inline completion followed by rejection on lane 1 must not retire
      // lane 0 while its successful asynchronous connect is still pending.
      assert(rc == flagcxSuccess && !connector.lanes[1].closed);
      assert(barexResetConnect(&handle) == flagcxSuccess);
      connector.retained(&connector.lanes[0], {true});
      connector.retained = {};
      waitUntil([&] { return connector.lanes[1].closed.load(); });
    } else {
      assert(rc == (mode == 0 ? flagcxSystemError : flagcxInternalError));
    }
    assert(!out && !handle.connectState && runtime.channelComm.empty());
    assert(connector.lanes[0].closed == 1);
    assert(connector.lanes[1].closed == (mode != 1));
  }
  for (Mode mode : {reject, inlineOk, inlineFail, lateOk, lateFail, drop,
                    dropAfterReset, afterDelete, partial, uncertain, race, closeThrows}) {
    Pool pool;
    Connector connector;
    XChannel first, last;
    BarexRuntime runtime;
    runtime.mempool = &pool;
    runtime.connectors.push_back(&connector);
    auto &cleanup = runtime.helloCleanup;
    cleanup.worker = std::thread(&BarexHelloCleanup::run, &cleanup);
    auto st = std::make_shared<BarexConnectState>();
    st->runtime = &runtime;
    st->connectorDev = 0;
    if (mode == partial) st->channels.push_back(&first);
    last.mode = mode == partial ? drop : mode;
    st->channels.push_back(&last);
    st->connectDone = st->connectStarted = st->channelCount = st->channels.size();
    BarexNetHandle handle{BAREX_CONN_CONNECTING, 1,
                           new std::shared_ptr<BarexConnectState>(st)};
    void *comm = nullptr;
    assert(progress(&runtime, &handle, &comm) == flagcxSuccess && !comm);
    const int lane = mode == partial;
    if (mode == partial) assert(pool.released[0] == 1);
    if (mode == lateOk || mode == lateFail) last.late({mode == lateOk});
    if (mode <= lateFail) {
      last.late({false});
      assert(st->helloFailed == (mode == reject || mode == inlineFail || mode == lateFail));
      assert(st->helloDone == 1 && pool.released[0] == 1);
    }
    if (mode == drop || mode == partial || mode == uncertain) {
      assert(progress(&runtime, &handle, &comm) == flagcxInternalError && !comm);
    } else {
      assert(barexResetConnect(&handle) == flagcxSuccess);
    }
    assert(!handle.connectState && runtime.channelComm.empty());
    assert(barexResetConnect(&handle) == flagcxSuccess);
    if (mode >= drop) {
      waitUntil([&] { return last.attempts >= 2; });
      assert(!pool.released[lane] && !last.closed);
      if (mode == partial) assert(first.closed == 1 && !first.attempts);
      if (mode == dropAfterReset) {
        DoneCallback copy = last.late;
        last.late = {};
        assert(!st->helloFailed);
        copy = {};
        assert(st->helloFailed && !pool.released[lane]);
      }
      std::weak_ptr<BarexConnectState> weak = st;
      if (mode == dropAfterReset) st.reset(); // only the worker owns it now
      last.busy = false;
      if (mode == race) last.late({true});
      if (mode == closeThrows) {
        waitUntil([&] { return last.closed.load(); });
        assert(!pool.released[lane]);
        last.late({false});
      }
      waitUntil([&] { return last.closed && pool.released[lane]; });
      if (mode == dropAfterReset) waitUntil([&] { return weak.expired(); });
      if (last.late) last.late({true});
    }
    if (st) waitUntil([&] { return st->helloDone == st->helloStarted; });
    assert(last.closed == 1 && pool.released[lane] == 1);
  }
  // A synchronous error still fails the handshake if the inline callback
  // already returned its buffer. Also reject an error on the very last lane.
  for (int failAt : {0, 1, 2}) {
    Pool pool;
    Connector connector;
    XChannel lanes[3];
    lanes[failAt].mode = inlineThenReject;
    BarexRuntime runtime;
    runtime.mempool = &pool;
    runtime.connectors.push_back(&connector);
    auto st = std::make_shared<BarexConnectState>();
    st->runtime = &runtime;
    st->connectorDev = 0;
    st->channels = {&lanes[0], &lanes[1], &lanes[2]};
    st->connectDone = st->connectStarted = st->channelCount = 3;
    BarexNetHandle handle{BAREX_CONN_CONNECTING, 1,
                           new std::shared_ptr<BarexConnectState>(st)};
    void *comm = nullptr;
    assert(progress(&runtime, &handle, &comm) == flagcxSuccess && !comm);
    assert(st->helloFailed && st->helloStarted == failAt + 1);
    assert(st->helloDone == st->helloStarted);
    assert(progress(&runtime, &handle, &comm) == flagcxInternalError && !comm);
    assert(!handle.connectState && runtime.channelComm.empty());
    for (int i = 0; i < 3; ++i) {
      if (lanes[i].late) lanes[i].late({true});
      assert(lanes[i].closed == 1 && pool.released[i] == (i <= failAt));
    }
  }
}
""")

    def barex_one_sided_source(self):
        adaptor = (ROOT / "flagcx/adaptor/net/barex_adaptor.cc").read_text()
        submit = adaptor[adaptor.index("static flagcxResult_t barexIput("):
                         adaptor.index("static flagcxResult_t\nbarexIputBatch(")]
        return self.barex_request_source() + r"""
#include <pthread.h>
#define FLAGCXCHECK(call) do { auto rc = (call); if (rc != flagcxSuccess) return rc; } while (0)
struct flagcxOneSideHandleInfo {};
static flagcxResult_t barexSelectOneSidedChannel(BarexComm *comm, XChannel **ch,
                                                 uint32_t *lane) {
  *ch = comm->channel;
  *lane = 0;
  return flagcxSuccess;
}
static void barexRecordOneSidedLane(uint32_t) {}
static flagcxResult_t barexPrepareOneSided(
    BarexComm *, XChannel *, const flagcxOneSideHandleInfo *, int, uint64_t,
    const flagcxOneSideHandleInfo *, int, uint64_t, size_t, memp_t *mem,
    uint64_t *, uint32_t *) {
  *mem = {};
  return flagcxSuccess;
}
""" + submit

    def test_barex_drain_waits_for_idle_then_retires_each_lane_once(self):
        self.compile_and_run(self.barex_request_source() + r"""
int main() {
  BarexRuntime runtime(nullptr);
  Connector connector;
  runtime.connectors.push_back(&connector);
  XChannel lanes[2]{};
  auto *comm = new BarexComm;
  comm->isSend = true;
  comm->runtime = &runtime;
  BarexRequest *reqs[2];
  int calls[2] = {};
  for (int i = 0; i < 2; ++i) {
    comm->channels.push_back(&lanes[i]);
    runtime.channelComm[&lanes[i]] = comm;
    reqs[i] = comm->allocRequest();
    assert(barexSubmitSingle(reqs[i], &lanes[i], [&](DoneCallback cb) {
      lanes[i].late = cb;
      return flagcxSuccess;
    }) == flagcxSuccess);
  }
  connector.close = [&](XChannel *ch) -> int {
    const int i = ch - lanes;
    assert(!runtime.channelComm.count(ch));
    if (++calls[i] == 1 && i == 1) return accl::barex::BAREX_ERR_CHANNEL_STAT;
    return accl::barex::BAREX_SUCCESS;
  };
  auto probe = [&] {
    comm->nextCloseProbe = std::chrono::steady_clock::now() - std::chrono::seconds(2);
    barexProgressP2pDrain(comm, false);
  };
  barexProgressP2pDrain(comm, false);
  assert(!calls[0] && !calls[1]);
  busy = true;
  probe();
  busy = false;
  throwIdle = true;
  probe();
  throwIdle = false;
  barexProgressP2pDrain(comm, true);
  barexProgressP2pDrain(comm, false);
  assert(comm->state == BAREX_COMM_ACTIVE && !calls[0] && !calls[1]);
  probe();
  assert(calls[0] == 1 && calls[1] == 1 && comm->activeCallbacks == 1);
  int done = 0;
  assert(flagcxBarexRuntimeP2pTest(reqs[0], &done, nullptr) == flagcxSystemError && done);
  assert(flagcxBarexRuntimeP2pTest(reqs[1], &done, nullptr) == flagcxSuccess && !done);
  lanes[1].late(flagcxSuccess);
  assert(flagcxBarexRuntimeP2pTest(reqs[1], &done, nullptr) == flagcxSuccess && done);
  assert(barexCloseComm(comm) == flagcxSuccess);
  assert(calls[0] == 1 && calls[1] == 2);
  for (auto &lane : lanes) lane.late(flagcxSuccess);
}
""")

    def test_barex_close_and_drain_last_abandoned_send(self):
        self.compile_and_run(self.barex_request_source() + r"""
int main() {
  for (bool drain : {false, true}) {
    for (bool throws : {false, true}) {
      BarexRuntime runtime(nullptr);
      Connector connector;
      runtime.connectors.push_back(&connector);
      XChannel lane{};
      auto *comm = new BarexComm;
      comm->isSend = true;
      comm->runtime = &runtime;
      comm->channels.push_back(&lane);
      runtime.channelComm[&lane] = comm;
      auto *req = comm->allocRequest();
      assert(barexSubmitSingle(req, &lane, [&](DoneCallback cb) {
        lane.late = cb;
        return flagcxSuccess;
      }) == flagcxSuccess);
      busy = !throws;
      throwIdle = throws;
      lane.late = nullptr;
      assert(req->state == BAREX_REQ_ABANDONED && !comm->activeCallbacks);
      int attempts = 0;
      connector.close = [&](XChannel *ch) {
        assert(ch == &lane && runtime.channelComm.empty() && !req->lane);
        return ++attempts == 1 ? accl::barex::BAREX_ERR_CHANNEL_STAT
                               : accl::barex::BAREX_SUCCESS;
      };
      auto retry = [&] {
        comm->nextCloseProbe = std::chrono::steady_clock::now();
        barexProgressP2pDrain(comm, false);
      };
      if (drain) {
        barexProgressP2pDrain(comm, true);
        assert(!attempts);
        retry();
      } else {
        assert(barexCloseComm(comm) == flagcxInProgress);
      }
      int done = 1;
      assert(attempts == 1 && req->state == BAREX_REQ_ABANDONED);
      assert(barexTest(req, &done, nullptr) == flagcxSuccess && !done);
      if (drain) {
        retry();
        assert(barexTest(req, &done, nullptr) == flagcxSystemError && done);
      }
      assert(barexCloseComm(comm) == flagcxSuccess && attempts == 2);
    }
  }
}
""")

    def test_barex_close_uncertain_deletion_keeps_request_until_callback(self):
        self.compile_and_run(self.barex_request_source() + r"""
int main() {
  for (bool throws : {false, true}) {
    BarexRuntime runtime(nullptr);
    Connector connector;
    runtime.connectors.push_back(&connector);
    XChannel lane{};
    auto *comm = new BarexComm;
    comm->isSend = true;
    comm->runtime = &runtime;
    comm->channels.push_back(&lane);
    auto *req = comm->allocRequest();
    assert(barexSubmitSingle(req, &lane, [&](DoneCallback cb) {
      lane.late = cb;
      return flagcxSuccess;
    }) == flagcxSuccess);
    connector.close = [&](XChannel *) {
      assert(!destroyed++);
      if (throws) throw std::bad_alloc();
      return -1;
    };
    assert(barexCloseComm(comm) == flagcxInProgress);
    assert(barexCloseComm(comm) == flagcxInProgress);
    int done = 1;
    assert(barexTest(req, &done, nullptr) == flagcxSuccess && !done);
    assert(flagcxBarexRuntimeP2pTest(req, &done, nullptr) == flagcxSystemError && !done);
    assert(comm->activeCallbacks == 1 && !req->lane);
    lane.late(flagcxSuccess);
    assert(barexTest(req, &done, nullptr) == flagcxSuccess && done);
    assert(barexCloseComm(comm) == flagcxSuccess && destroyed == 1);
    destroyed = 0;
  }
}
""")

    def test_barex_destroy_retains_batch_until_all_slots_retire(self):
        self.compile_and_run(self.barex_request_source() + r"""
static void exercise(bool dropped, bool unknown = false) {
  BarexRuntime runtime(nullptr);
  Connector connector;
  runtime.connectors.push_back(&connector);
  XChannel lane{};
  auto *comm = new BarexComm;
  comm->isSend = true;
  comm->runtime = &runtime;
  comm->channels.push_back(&lane);
  BarexRequest *slots[] = {comm->allocRequest(), comm->allocRequest()};
  auto batch = std::make_shared<int>(42);
  std::weak_ptr<int> pin = batch;
  assert(barexSubmit(comm, slots, 2, &lane, [&](DoneCallback done) {
    lane.late = done;
    return flagcxSuccess;
  }, [slots, batch](flagcxResult_t rc, BarexCompletion completion) {
    for (auto *slot : slots) barexCompleteData(slot, rc, completion, batch);
  }) == flagcxSuccess);
  batch.reset();
  busy = true;
  if (dropped) lane.late = nullptr;
  int attempts = 0;
  connector.close = [&](XChannel *) -> int {
    assert(!pin.expired());
    if (unknown) { ++attempts; return -1; }
    return ++attempts == 1 ? accl::barex::BAREX_ERR_CHANNEL_STAT
                           : accl::barex::BAREX_SUCCESS;
  };
  if (unknown) {
    assert(barexCloseComm(comm) == flagcxInProgress);
    busy = false; // Never probe a lane once deletion is ambiguous.
    assert(barexCloseComm(comm) == flagcxInProgress);
    for (auto *slot : slots) {
      int done = 1;
      assert(!slot->lane && barexTest(slot, &done, nullptr) == flagcxSuccess && !done);
    }
    assert(attempts == 1 && !pin.expired());
    delete comm; // End the mock lifetime without a real DMA operation.
    return;
  }
  comm->beginClose();
  assert(barexProgressSendClose(comm) == flagcxInProgress);
  assert(!pin.expired() && comm->activeCallbacks == size_t(!dropped));
  assert(barexProgressSendClose(comm) == flagcxSuccess);
  assert(!comm->activeCallbacks && !pin.expired());
  int done = 0;
  for (auto *slot : slots) {
    assert(!pin.expired());
    assert(barexTest(slot, &done, nullptr) == flagcxSystemError && done);
  }
  assert(pin.expired() && barexCloseComm(comm) == flagcxSuccess);
  if (!dropped) lane.late(flagcxSuccess);
}
int main() {
  exercise(false);
  exercise(true);
  exercise(true, true);
}
""")

    def test_barex_close_retires_successful_retained_send(self):
        self.compile_and_run(self.barex_one_sided_source() + r"""
#include <unistd.h>
int main() {
  alarm(10);
  for (auto post : {barexIput, barexIget}) {
    for (int mode : {0, 1, 2}) {
      BarexRuntime runtime(nullptr);
      XChannel channel{3, {}};
      auto *comm = new BarexComm;
      comm->runtime = &runtime;
      comm->channel = &channel;
      comm->channels.push_back(&channel);
      comm->isSend = true;
      runtime.channelComm[&channel] = comm;
      void *req = nullptr;
      assert(post(comm, 0, 0, 64, 0, 1, nullptr, nullptr, &req) == flagcxSuccess);
      assert(channel.late && comm->activeCallbacks == 1);
      assert(!static_cast<BarexRequest *>(req)->uncertain);
      int attempts = 0;
      Connector connector;
      runtime.connectors.push_back(&connector);
      connector.close = [&](XChannel *ch) -> int {
        assert(ch == &channel && runtime.channelComm.empty());
        if (++attempts == 1) return accl::barex::BAREX_ERR_CHANNEL_STAT;
        assert(attempts == 2);
        if (mode == 0) ch->late = nullptr;
        if (mode == 1) ch->late(flagcxSuccess);
        // In mode 2 the SDK retains a copy beyond channel deletion.
        destroyed = 1;
        return accl::barex::BAREX_SUCCESS;
      };
      assert(barexCloseComm(comm) == flagcxInProgress);
      assert(attempts == 1 && comm->activeCallbacks == 1);
      assert(comm->state == BAREX_COMM_CLOSING);
      int done = 1;
      assert(barexTest(req, &done, nullptr) == flagcxSuccess && !done);
      assert(barexCloseComm(comm) == flagcxSuccess);
      assert(attempts == 2 && destroyed == 1);
      if (channel.late) channel.late(flagcxSuccess);
      destroyed = 0;
    }
  }
  alarm(0);
}
""")

    def test_barex_p2p_reports_pending_put_and_get_errors_before_retirement(self):
        self.compile_and_run(self.barex_one_sided_source() + r"""
int main() {
  auto exercise = [](decltype(&barexIput) post, bool retained, bool deliverLate) {
    BarexComm comm;
    XChannel channel{3, {}, retained};
    comm.isSend = true;
    busy = true;
    // A healthy request on the same comm must keep its own result.
    XChannel sibling{3, {}};
    comm.channel = &sibling;
    void *healthy = nullptr;
    assert(post(&comm, 0, 0, 64, 0, 1, nullptr, nullptr, &healthy) == flagcxSuccess);
    comm.channel = &channel;
    void *request = nullptr;
    assert(post(&comm, 0, 0, 64, 0, 1, nullptr, nullptr, &request) == flagcxSuccess);
    auto *req = static_cast<BarexRequest *>(request);
    assert(req && channel.late);
    int done = 1;
    if (!retained) {
      assert(flagcxBarexRuntimeP2pTest(req, &done, nullptr) == flagcxSuccess && !done);
      channel.late = nullptr;
    }
    assert(comm.submissionStatus() == flagcxSystemError);
    assert(flagcxBarexRuntimeP2pTest(healthy, &done, nullptr) == flagcxSuccess && !done);
    sibling.late(flagcxSuccess);
    assert(flagcxBarexRuntimeP2pTest(healthy, &done, nullptr) == flagcxSuccess && done);
    auto checkPendingError = [&] {
      assert(barexTest(req, &done, nullptr) == flagcxSuccess && !done);
      assert(flagcxBarexRuntimeP2pTest(req, &done, nullptr) == flagcxSystemError);
      assert(!done && req->state == (retained ? BAREX_REQ_PENDING : BAREX_REQ_ABANDONED));
      assert(comm.activeCallbacks == size_t(retained));
    };
    checkPendingError();
    busy = false;
    throwDead = true;
    checkPendingError();
    throwDead = false;
    throwIdle = true;
    checkPendingError();
    throwIdle = false;
    if (deliverLate) channel.late(flagcxSuccess);
    assert(flagcxBarexRuntimeP2pTest(req, &done, nullptr) == flagcxSystemError);
    assert(done && req->state == BAREX_REQ_FREE && !comm.activeCallbacks);
  };
  for (auto post : {barexIput, barexIget}) {
    exercise(post, false, false);
    exercise(post, true, false);
    exercise(post, true, true);
  }
}
""")

    def test_barex_relay_rpc_cancels_only_failed_sends(self):
        proxy = (ROOT / "flagcx/core/proxy.cc").read_text()
        header = (ROOT / "flagcx/core/include/proxy.h").read_text()
        adaptor = (ROOT / "flagcx/adaptor/net/barex_adaptor.cc").read_text()
        rpc = header[header.index("struct flagcxProxyAsyncOp {"):
                     header.index("struct flagcxProxyRpcReadState {")]
        self.compile_and_run(self.barex_request_source() + r"""
#define USE_ACCL_BAREX 1
namespace barexnet {
using ::BarexRequest;
using ::BAREX_COMM_CLOSING;
using ::barexProgressP2pDrain;
}
""" + production_function(adaptor, "flagcxBarexCancelRequest") + r"""
struct flagcxProxyArgs {
  bool copyUncertain, nativeUncertain;
  void *pendingCopyEvents[1];
  struct { void *requests[1]; } subs[1];
};
""" + rpc + r"""
enum { TRANSPORT_NET, flagcxProxyMsgSendRecv, flagcxProxyMsgConnect,
       flagcxProxyMsgRegister };
struct Device { flagcxResult_t eventQuery(void *) { abort(); } } *deviceAdaptor;
struct Net {
  decltype(&barexTest) test;
  flagcxResult_t (*resetConnect)(void *), (*resetListenAccept)(void *);
} flagcxNetBarex{barexTest};
struct sendNetResources { Net *netAdaptor; void *netSendComm; };
struct recvNetResources { Net *netAdaptor; void *netRecvComm, *netListenComm; };
struct flagcxProxyConnection {
  bool send;
  int transport;
  void *transportResources;
  flagcxProxyAsyncOp *activeRelayOp;
};
struct flagcxProxyLocalPeer { int sock; };
static int releases, replies;
static void proxyReleaseRetiredRelaySlot(flagcxProxyAsyncOp *) { ++releases; }
static void asyncProxyOpDequeue(flagcxProxyLocalPeer *, flagcxProxyAsyncOp *) {}
static void flagcxProxyRecordConnectionError(flagcxProxyConnection *, flagcxResult_t) {}
static flagcxResult_t flagcxSocketSend(int *, void *, size_t) {
  ++replies;
  return flagcxSuccess;
}
""" + production_function(proxy, "proxyRetireAccepted") + "\n" + production_function(
            proxy, "proxyServiceCompleteOp") + r"""
int main() {
  for (auto reason : {flagcxSuccess, flagcxInternalError, flagcxRemoteError}) {
    BarexRuntime runtime(nullptr);
    Connector connector;
    runtime.connectors.push_back(&connector);
    XChannel lane{};
    auto *comm = new BarexComm;
    comm->isSend = true;
    comm->runtime = &runtime;
    comm->channels.push_back(&lane);
    auto *req = comm->allocRequest();
    assert(barexSubmitSingle(req, &lane, [&](DoneCallback cb) {
      lane.late = cb;
      return flagcxSuccess;
    }) == flagcxSuccess);
    int attempts = 0;
    connector.close = [&](XChannel *) {
      assert(!releases);
      return ++attempts == 1 ? accl::barex::BAREX_ERR_CHANNEL_STAT
                             : accl::barex::BAREX_SUCCESS;
    };
    replies = releases = 0;
    flagcxProxyAsyncOp op{};
    sendNetResources resources{&flagcxNetBarex, comm};
    flagcxProxyConnection conn{true, TRANSPORT_NET, &resources, &op};
    op.connection = &conn;
    op.type = flagcxProxyMsgSendRecv;
    op.args.subs[0].requests[0] = req;
    op.beginCleanup(flagcxInProgress);
    flagcxProxyLocalPeer peer{};
    int count = 1;
    auto *owner = &op;
    auto progress = [&](flagcxResult_t result) {
      comm->nextCloseProbe = std::chrono::steady_clock::now();
      return proxyServiceCompleteOp(&peer, &owner, &count, result);
    };
    assert(progress(flagcxSuccess) == flagcxInProgress);
    assert(!attempts && !releases && !replies && !op.cleanupOnly());
    if (reason == flagcxSuccess) {
      lane.late(flagcxSuccess);
      assert(progress(flagcxSuccess) == flagcxSuccess);
      assert(!attempts && comm->state == BAREX_COMM_ACTIVE);
      comm->channels.clear(); // The fixture only models forced deletion.
    } else {
      if (reason == flagcxRemoteError) {
        op.beginCleanup(reason); // disconnected before the first reply
        assert(progress(flagcxSuccess) == flagcxInProgress);
      } else {
        assert(progress(reason) == flagcxSuccess);
        op.beginCleanup(flagcxRemoteError); // disconnect after the error reply
      }
      assert(op.cleanupReason == reason && comm->firstError == reason);
      assert(attempts == 1 && !releases && owner && conn.activeRelayOp == owner);
      assert(progress(flagcxSuccess) == flagcxSuccess);
      assert(attempts == 2 && !comm->activeCallbacks);
    }
    assert(!owner && !count && !conn.activeRelayOp && releases == 1);
    assert(replies == int(reason != flagcxRemoteError));
    assert(barexCloseComm(comm) == flagcxSuccess);
  }
}
""")

    def test_barex_rma_proxy_waits_for_abandoned_put_and_get(self):
        hetero = (ROOT / "flagcx/core/flagcx_hetero.cc").read_text()
        poll = production_function(hetero, "flagcxRmaProxyPollNonPersistCompletion")
        self.compile_and_run(self.barex_one_sided_source() + r"""
// One peer, one queued descriptor, no extra GET visibility flush.
enum { FLAGCX_RMA_COMPLETION_FLUSH_PENDING = 1 };
struct flagcxRmaDesc {
  flagcxRmaDesc *next = nullptr;
  void *request = nullptr;
  flagcxResult_t completionResult = flagcxSuccess;
  int completionStage = 0, getDataComplete = 0;
  uint64_t getSequence = 0;
  uint32_t getVisibilityDomain = UINT32_MAX;
};
struct Net { decltype(&barexTest) test; };
struct flagcxHeteroComm { Net *netAdaptor; };
struct flagcxNetGetVisibilityDomain { uint64_t visibleGetSequence; };
struct flagcxRmaProxyState {
  flagcxHeteroComm *comm;
  flagcxRmaDesc *inProgressQueues[1];
  int inFlights[1] = {1};
  bool useStreamOps = true;
  pthread_mutex_t doneMutex;
  pthread_cond_t doneCond;
  uint32_t *activeGetVisibilityDomains = nullptr, *activeGetVisibilityCounts = nullptr;
  size_t queueSize = 1;
  flagcxNetGetVisibilityDomain *getVisibilityDomains = nullptr;
  int completed = 0, freed = 0;
};
static flagcxRmaDesc *flagcxIntruQueueHead(flagcxRmaDesc **q) { return *q; }
static void flagcxIntruQueueDelete(flagcxRmaDesc **q, flagcxRmaDesc *d) {
  assert(*q == d);
  *q = d->next;
}
static void flagcxRmaProxyCompleteDesc(flagcxRmaProxyState *proxy, int,
                                       flagcxRmaDesc *, flagcxResult_t result) {
  assert(result == flagcxSystemError);
  ++proxy->completed;
}
static void flagcxRmaDescDestroy(flagcxRmaProxyState *proxy, flagcxRmaDesc *) {
  ++proxy->freed;
}
static void flagcxRmaProxyRecordPendingError(flagcxRmaProxyState *) { abort(); }
static bool flagcxRmaProxyProgressGetVisibilityDomain(flagcxRmaProxyState *, int, int) {
  abort();
}
static void flagcxRmaProxyPruneGetVisibilityDomains(flagcxRmaProxyState *, int) {}
""" + poll + r"""
int main() {
  auto exercise = [](decltype(&barexIput) post, bool retained) {
    BarexComm comm;
    XChannel channel{3, {}, retained};
    comm.isSend = true;
    comm.channel = &channel;
    flagcxRmaDesc desc;
    assert(post(&comm, 0, 0, 64, 0, 1, nullptr, nullptr, &desc.request) == flagcxSuccess);
    auto *req = static_cast<BarexRequest *>(desc.request);
    assert(req && channel.late);
    Net net{barexTest};
    flagcxHeteroComm host{&net};
    flagcxRmaProxyState proxy;
    proxy.comm = &host;
    proxy.inProgressQueues[0] = &desc;

    busy = true;
    if (!retained) channel.late = nullptr;
    assert(comm.submissionStatus() == flagcxSystemError);
    auto checkPending = [&] {
      assert(!flagcxRmaProxyPollNonPersistCompletion(&proxy, 0));
      assert(proxy.inProgressQueues[0] == &desc && proxy.inFlights[0] == 1);
      assert(desc.request == req);
      assert(req->state == (retained ? BAREX_REQ_PENDING : BAREX_REQ_ABANDONED));
      assert(!proxy.completed && !proxy.freed);
    };
    checkPending();
    busy = false;
    throwDead = true;
    checkPending();
    throwDead = false;
    assert(flagcxRmaProxyPollNonPersistCompletion(&proxy, 0));
    assert(!proxy.inProgressQueues[0] && !proxy.inFlights[0]);
    assert(req->state == BAREX_REQ_FREE);
    assert(!flagcxRmaProxyPollNonPersistCompletion(&proxy, 0));
    assert(proxy.completed == 1 && proxy.freed == 1);
  };
  for (auto post : {barexIput, barexIget}) {
    exercise(post, false);
    exercise(post, true);
  }
}
""")

    def test_barex_poll_detects_dead_lane_after_successful_submit(self):
        self.compile_and_run(self.barex_request_source() + r"""
int main() {
  // Include early IMM and a batch sharing one callback across two slots.
  enum Kind { data, cts, earlyImm, batch };
  for (Kind kind : {data, cts, earlyImm, batch}) {
    Pool pool;
    BarexRuntime runtime(&pool);
    auto *comm = new BarexComm;
    auto holder = std::make_shared<XChannel>(XChannel{3, {}});
    auto *channel = holder.get();
    comm->runtime = &runtime;
    comm->channel = channel;
    comm->isSend = kind == data || kind == batch;
    BarexRequest *req = nullptr, *sibling = nullptr;
    BarexMr mr{};
    if (comm->isSend) {
      flagcxBarexSubmission submission(comm);
      req = comm->allocRequest();
      auto submit = [&](DoneCallback cb) {
        channel->late = cb;
        return flagcxSuccess;
      };
      if (kind == batch) {
        sibling = comm->allocRequest();
        BarexRequest *slots[] = {req, sibling};
        assert(barexSubmit(comm, slots, 2, channel, submit,
            [=](flagcxResult_t status, BarexCompletion completion) {
              barexCompleteData(req, status, completion);
              barexCompleteData(sibling, status, completion);
            }) == flagcxSuccess);
      } else {
        assert(barexSubmitSingle(req, channel, submit) == flagcxSuccess);
      }
    } else {
      comm->recvChannel = holder;
      runtime.channelComm[channel] = comm;
      comm->channels.push_back(channel);
      void *handle = &mr, *buf = &mr, *request = nullptr;
      size_t size = 1;
      assert(barexIrecv(comm, 1, &buf, &size, nullptr, &handle, nullptr,
                        &request) == flagcxSuccess && request);
      req = static_cast<BarexRequest *>(request);
      if (kind == earlyImm)
        Callback{&runtime}.OnImmRecvCall(channel, req->slot);
    }
    assert(comm->state == BAREX_COMM_ACTIVE && !req->uncertain);
    int done = 0;
    busy = true;
    checkedLane = false;
    constexpr unsigned interval = BarexRequest::kDeathProbeInterval;
    static_assert(interval > 1, "avoid probing on every poll");
    for (unsigned i = 1; i < interval; ++i)
      assert(barexTest(req, &done, nullptr) == flagcxSuccess && !done);
    assert(!checkedLane);
    assert(barexTest(req, &done, nullptr) == flagcxSuccess);
    assert(done == (kind == earlyImm));
    assert(checkedLane && !pool.released && comm->activeCallbacks == 1);
    if (kind == earlyImm) {
      // The payload is complete. Only the control buffer is still in use.
      assert(comm->allocRequest() == req);
      channel->late(flagcxRemoteError);
      assert(req->state == BAREX_REQ_PENDING && !comm->activeCallbacks);
      assert(comm->firstError == flagcxRemoteError && pool.released == 1);
      barexReleaseRequest(req);
      assert(barexCloseComm(comm) == flagcxSuccess);
      busy = false;
      continue;
    }
    // A failing probe must leave the callback armed until death is confirmed.
    channelDead = true;
    throwDead = true;
    for (unsigned i = 0; i < interval; ++i)
      assert(barexTest(req, &done, nullptr) == flagcxSuccess && !done);
    assert(comm->activeCallbacks == 1 && !pool.released);
    throwDead = false;
    for (unsigned i = 0; i < interval && !done; ++i) {
      auto rc = barexTest(req, &done, nullptr);
      assert(rc == (done ? flagcxSystemError : flagcxSuccess));
    }
    assert(done && !comm->activeCallbacks && comm->state == BAREX_COMM_FAILED);
    if (sibling)
      assert(barexTest(sibling, &done, nullptr) == flagcxSystemError && done);
    assert(comm->allocRequest() == req && req->pendingPolls == 0);
    channel->late(flagcxSuccess);
    assert(req->state == BAREX_REQ_PENDING && !comm->activeCallbacks);
    barexReleaseRequest(req);
    assert(barexCloseComm(comm) == flagcxSuccess);
    channel->late(flagcxSuccess);
    assert(pool.released == (kind == cts));
    channelDead = busy = false;
  }
}
""")

    def test_barex_close_stops_retained_cts_before_or_after_imm(self):
        self.compile_and_run(self.barex_request_source() + r"""
#include <unistd.h>
int main() {
  alarm(8);
  for (bool early : {true, false}) {
    for (int mode : {0, 1, 2}) {
      Pool pool;
      BarexRuntime runtime(&pool);
      auto *comm = new BarexComm;
      auto holder = std::make_shared<XChannel>(XChannel{3, {}});
      auto *channel = holder.get();
      comm->runtime = &runtime;
      comm->channel = channel;
      comm->recvChannel = holder;
      comm->channels.push_back(channel);
      runtime.channelComm[channel] = comm;
      BarexMr mr{};
      char dest[2]{};
      auto receive = [&](int i) {
        void *handle = &mr, *buf = dest + i, *request = nullptr;
        size_t size = 1;
        assert(barexIrecv(comm, 1, &buf, &size, nullptr, &handle, nullptr,
                          &request) == flagcxSuccess && request);
        return static_cast<BarexRequest *>(request);
      };
      auto *first = receive(0);
      DoneCallback late;
      late.swap(channel->late);
      if (early) {
        Callback cb{&runtime};
        cb.OnImmRecvCall(channel, first->slot);
        assert(first->state == BAREX_REQ_IMM_RECEIVED);
      }
      channel->mode = 2;
      auto *sibling = receive(1);
      assert(sibling->state == BAREX_REQ_WAIT_IMM && pool.released == 1);
      // A failed death probe must neither block Close nor release a buffer.
      throwDead = true;
      assert(barexCloseComm(comm) == flagcxInProgress && !destroyed);
      throwDead = false;
      assert(barexCloseComm(comm) == flagcxInProgress);
      assert(destroyed == 1 && runtime.channelComm.empty());
      assert(comm->activeCallbacks == 1 && pool.released == 1);
      assert(barexCloseComm(comm) == flagcxInProgress);
      int done = 1;
      assert(barexTest(first, &done, nullptr) == flagcxSuccess && !done);
      if (mode == 1) late(flagcxSuccess);
      if (mode == 2) late = nullptr;
      assert(barexTest(sibling, &done, nullptr) == flagcxSuccess && !done);
      assert(barexCloseComm(comm) == flagcxInProgress);
      holder.reset();
      auto expected = early && mode == 1 ? flagcxSuccess : flagcxSystemError;
      assert(barexTest(first, &done, nullptr) == expected && done);
      assert(barexTest(sibling, &done, nullptr) == flagcxSystemError && done);
      assert(barexCloseComm(comm) == flagcxSuccess);
      if (late) late(flagcxSuccess);
      assert(pool.releases[0] == 1 && pool.releases[1] == 1 && destroyed == 1);
      destroyed = 0;
    }
  }
  alarm(0);
}
""")

    def test_barex_synchronous_cts_rejection_stops_only_fatal_receives(self):
        self.compile_and_run(self.barex_request_source() + r"""
int main() {
  for (int mode : {7, 1}) {
    for (bool concurrent : {false, true}) {
      Pool pool;
      BarexRuntime runtime(&pool);
      auto *comm = new BarexComm;
      auto holder = std::make_shared<XChannel>(XChannel{mode, {}});
      auto *channel = holder.get();
      comm->runtime = &runtime;
      comm->channel = channel;
      comm->recvChannel = holder;
      comm->channels.push_back(channel);
      runtime.channelComm[channel] = comm;
      BarexMr mr{};
      void *handle = &mr, *buf = &mr, *req = nullptr;
      size_t size = 1;
      auto receive = [&] {
        return barexIrecv(comm, 1, &buf, &size, nullptr, &handle, nullptr, &req);
      };
      bool fatal = mode == 7;
      {
        flagcxBarexSubmission other(concurrent ? comm : nullptr);
        assert(receive() == (fatal ? flagcxRemoteError : flagcxInProgress));
        assert(!req && !comm->recvSeq && pool.released == 1);
        assert(comm->requests[0].state == BAREX_REQ_FREE);
        if (concurrent) assert(!destroyed && runtime.channelComm.count(channel));
      }
      assert(!comm->activeSubmissions && !comm->activeCallbacks);
      if (fatal) {
        // No published request exists to drive Test. The last submitter
        // must start retirement, even if nobody calls Close.
        assert(destroyed == 1 && runtime.channelComm.empty());
        assert(receive() == flagcxRemoteError && !req);
      } else {
        assert(!destroyed && runtime.channelComm.count(channel));
        channel->mode = 2;
        assert(receive() == flagcxSuccess && req && comm->recvSeq == 1);
        Callback cb{&runtime};
        cb.OnImmRecvCall(channel, static_cast<BarexRequest *>(req)->slot);
        int done = 0;
        assert(barexTest(req, &done, nullptr) == flagcxSuccess && done);
      }
      assert(barexCloseComm(comm) == flagcxSuccess);
      assert(pool.released == (fatal ? 1 : 2) && destroyed == int(fatal));
      destroyed = 0;
    }
  }
}
""")

    def test_barex_cts_gap_stops_siblings_and_sender_handles_wrap(self):
        self.compile_and_run(self.barex_request_source() + r"""
int main() {
  BarexMr mr{};
  char dest[2]{};
  // The failed slot may be taken first or not polled at all.
  for (int mode : {0, 1, 2, 3}) {
    Pool pool;
    BarexRuntime runtime(&pool);
    auto *comm = new BarexComm;
    auto holder = std::make_shared<XChannel>(XChannel{3, {}});
    auto *lane = holder.get();
    comm->runtime = &runtime;
    comm->channel = lane;
    comm->recvChannel = holder;
    comm->channels.push_back(lane);
    runtime.channelComm[lane] = comm;
    auto receive = [&](int i) {
      void *h = &mr, *buf = dest + i, *r = nullptr;
      size_t size = 1;
      assert(barexIrecv(comm, 1, &buf, &size, nullptr, &h, nullptr, &r) ==
             flagcxSuccess && r);
      return static_cast<BarexRequest *>(r);
    };
    auto *first = receive(0);
    DoneCallback complete;
    complete.swap(lane->late);
    assert(complete && !lane->late);
    lane->mode = 2;
    auto *second = receive(1);
    int done = 0;
    if (mode == 1)
      complete = nullptr;
    else {
      throwStatus = mode == 2;
      complete(flagcxRemoteError);
      throwStatus = false;
    }
    assert(second->state == BAREX_REQ_WAIT_IMM);
    if (mode == 0)
      assert(barexTest(first, &done, nullptr) == flagcxRemoteError && done);
    if (mode == 3)
      assert(barexCloseComm(comm) == flagcxInProgress);
    else
      assert(barexTest(second, &done, nullptr) == flagcxSuccess && !done);
    assert(destroyed == 1 && runtime.channelComm.empty());
    holder.reset();
    assert(barexTest(second, &done, nullptr) == flagcxSystemError && done);
    assert(barexCloseComm(comm) == flagcxSuccess && pool.released == 2);
    destroyed = 0;
  }

  BarexComm sender;
  XChannel lane{1, {}};
  sender.channel = &lane;
  sender.isSend = true;
  sender.sendExpectedSeq = UINT32_MAX;
  sender.ctsPending[0] = BarexCtsMsg{};
  void *r = nullptr;
  auto send = [&] { return barexIsend(&sender, dest, 1, 0, &mr, nullptr, &r); };
  for (unsigned i = 0; i < BarexRequest::kDeathProbeInterval; ++i)
    assert(send() == flagcxSuccess && !r);
  assert(checkedLane && sender.sendExpectedSeq == UINT32_MAX);
  sender.ctsPending[UINT32_MAX] = BarexCtsMsg{};
  assert(send() == flagcxInProgress && !r && sender.ctsPending.size() == 2);
  lane.mode = 2;
  for (int i : {1, 0}) {
    assert(send() == flagcxSuccess && r && sender.ctsPending.size() == i);
    int done = 0;
    assert(barexTest(r, &done, nullptr) == flagcxSuccess && done);
  }
  assert(sender.sendExpectedSeq == uint64_t(UINT32_MAX) + 2);
  channelDead = throwDead = true;
  for (unsigned i = 0; i < BarexRequest::kDeathProbeInterval; ++i)
    assert(send() == flagcxSuccess && !r);
  throwDead = false;
  for (unsigned i = 1; i < BarexRequest::kDeathProbeInterval; ++i)
    assert(send() == flagcxSuccess && !r);
  assert(send() == flagcxRemoteError && !r);
  assert(sender.state == BAREX_COMM_FAILED);
}
""")

    def test_barex_close_retry_after_partial_cts_cleanup(self):
        self.compile_and_run(self.barex_request_source() + r"""
int main() {
  for (bool disconnect : {false, true}) {
    auto *comm = new BarexComm;
    Pool pool;
    BarexRuntime runtime(&pool);
    auto holder = std::make_shared<XChannel>(XChannel{3, {}});
    auto *channel = holder.get();
    comm->runtime = &runtime;
    comm->channel = channel;
    comm->recvChannel = holder;
    comm->channels.push_back(channel);
    runtime.channelComm[channel] = comm;
    BarexMr mr{};
    char dest[2]{};
    auto receive = [&](int i) {
      void *handle = &mr, *buf = &dest[i], *request = nullptr;
      size_t size = 1;
      assert(barexIrecv(comm, 1, &buf, &size, nullptr, &handle, nullptr,
                        &request) == flagcxSuccess && request);
      return static_cast<BarexRequest *>(request);
    };
    auto *a = receive(0);
    DoneCallback first;
    first.swap(channel->late);
    assert(first && !channel->late);
    Callback cb{&runtime};
    cb.OnImmRecvCall(channel, a->slot);
    assert(a->state == BAREX_REQ_IMM_RECEIVED);
    channel->mode = 2;  // B's CTS completes inline, IMM is still outstanding.
    auto *b = receive(1);
    assert(b->state == BAREX_REQ_WAIT_IMM && pool.released == 1);
    first = nullptr;
    assert(a->state == BAREX_REQ_ABANDONED && a->abandonedBuffer && !a->lane);
    for (int i = 0; i < 3; ++i) {
      assert(barexCloseComm(comm) == flagcxInProgress);
      assert(a->state == BAREX_REQ_ERROR && !a->abandonedBuffer);
      assert(pool.releases[0] == 1 && pool.releases[1] == 1);
    }
    if (disconnect) {
      int done = 0;
      assert(barexTest(a, &done, nullptr) == flagcxSystemError && done);
      channelDead = true;
    } else {
      cb.OnImmRecvCall(channel, b->slot);
      assert(b->state == BAREX_REQ_DONE);
    }
    assert(barexCloseComm(comm) == flagcxSuccess);
    assert(pool.released == 2 && runtime.channelComm.empty());
    channelDead = false;
  }
}
""")

    def test_barex_request_rollback_and_callback_handoff(self):
        self.compile_and_run(self.barex_request_source() + r"""
int main() {
  // A successful Send can deliver the CTS even if interpreting the SDK
  // status later throws. Cover both notification orders and missing IMM.
  // A control-buffer release error also leaves the peer authorized to write.
  for (int mode = 0; mode < 8; ++mode) {
    const bool early = mode == 1 || mode == 3;
    const bool disconnectWhileActive = mode == 7;
    const bool loseImm = mode == 2 || mode == 5 || disconnectWhileActive;
    throwStatus = mode < 3;
    Pool pool;
    pool.failure = mode == 4 ? 1 : mode == 5 ? 2 : 0;
    BarexRuntime runtime(&pool);
    auto *comm = new BarexComm;
    auto holder = std::make_shared<XChannel>(XChannel{3, {}});
    auto *channel = holder.get();
    runtime.channelComm[channel] = comm;
    comm->runtime = &runtime;
    comm->channel = channel;
    comm->recvChannel = holder;
    comm->channels.push_back(channel);
    BarexMr mr{};
    void *handle = &mr, *data = &mr, *request = nullptr;
    size_t size = 1;
    assert(barexIrecv(comm, 1, &data, &size, nullptr, &handle, nullptr,
                     &request) == flagcxSuccess);
    auto *req = static_cast<BarexRequest *>(request);
    Callback callback{&runtime};
    int done = -1;
    if (early) {
      callback.OnImmRecvCall(channel, req->slot);
      assert(barexTest(request, &done, nullptr) == flagcxSuccess && !done);
    }
    channel->late(flagcxSuccess);
    assert(!comm->activeCallbacks && pool.released == 1);
    if (throwStatus || pool.failure)
      assert(comm->submissionStatus() == flagcxSystemError);
    if (!early && throwStatus) {
      assert(req->state == BAREX_REQ_CTS_UNKNOWN);
      auto late = std::move(channel->late);
      if (loseImm) {
        assert(barexCloseComm(comm) == flagcxInProgress);
      } else {
        assert(barexTest(req, &done, nullptr) == flagcxSuccess && !done);
      }
      assert(destroyed == 1 && runtime.channelComm.empty());
      assert(barexTest(req, &done, nullptr) == flagcxSuccess && !done);
      holder.reset();
      assert(barexTest(req, &done, nullptr) == flagcxSystemError && done);
      assert(barexCloseComm(comm) == flagcxSuccess);
      late(flagcxSuccess);
      assert(pool.released == 1);
      destroyed = 0;
      continue;
    }
    if (!early) {
      assert(barexTest(request, &done, nullptr) == flagcxSuccess && !done);
      assert(req->state == BAREX_REQ_WAIT_IMM);
      if (disconnectWhileActive) {
        // No local error or close precedes the remote disconnect.
        assert(comm->state == BAREX_COMM_ACTIVE);
        comm->recvChannel.reset();
        channelDead = true;
        assert(barexTest(request, &done, nullptr) == flagcxSuccess && !done);
        comm->recvChannel = holder;
      } else {
        assert(barexCloseComm(comm) == flagcxInProgress);
      }
      assert(runtime.channelComm.count(channel));
      if (loseImm) {
        channelDead = throwDead = true;
        assert(barexTest(request, &done, nullptr) == flagcxSuccess && !done);
        throwDead = false;
      } else {
        callback.OnImmRecvCall(channel, req->slot);
      }
    }
    auto expected = throwStatus || loseImm ? flagcxSystemError : flagcxSuccess;
    assert(barexTest(request, &done, nullptr) == expected && done);
    if (disconnectWhileActive) {
      assert(comm->state == BAREX_COMM_FAILED);
      assert(comm->submissionStatus() == flagcxSystemError);
    }
    assert(req->state == BAREX_REQ_FREE);
    assert(comm->allocRequest() == req);
    channel->late(flagcxRemoteError);
    callback.OnImmRecvCall(channel, req->slot);
    assert(req->state == BAREX_REQ_PENDING && pool.released == 1);
    barexReleaseRequest(req);
    assert(barexCloseComm(comm) == flagcxSuccess);
    assert(runtime.channelComm.empty());
    throwStatus = channelDead = false;
  }
  for (int round = 0; round < 100; ++round) {
    BarexComm comm;
    Pool pool;
    pool.failure = 1 + round % 2;
    BarexRuntime runtime(&pool);
    XChannel channel{3, {}};
    runtime.channelComm[&channel] = &comm;
    comm.runtime = &runtime;
    comm.channel = &channel;
    BarexMr mr{};
    void *handle = &mr, *data = &mr, *request = nullptr;
    size_t size = 1;
    assert(barexIrecv(&comm, 1, &data, &size, nullptr, &handle, nullptr,
                      &request) == flagcxSuccess);
    channel.late(flagcxSuccess);
    assert(comm.state == BAREX_COMM_FAILED && !comm.beginCallback());
    assert(flagcxBarexSubmission(&comm).result == flagcxSystemError);
    auto *req = static_cast<BarexRequest *>(request);
    assert(req->state == BAREX_REQ_WAIT_IMM);
    Callback callback{&runtime};
    callback.OnImmRecvCall(&channel, req->slot);
    assert(req->state == BAREX_REQ_DONE);
    barexReleaseRequest(req);
    callback.OnImmRecvCall(&channel, req->slot);
    assert(req->state == BAREX_REQ_FREE && !comm.activeCallbacks);
    assert(comm.submissionStatus() == flagcxSystemError && pool.released == 1);
    comm.beginClose();
    assert(comm.allocRequest() == req);
    callback.OnImmRecvCall(&channel, req->slot);
    assert(req->state == BAREX_REQ_PENDING && !comm.activeCallbacks);
  }
  // Missing CTS completion is not proof that the peer missed the CTS.
  // Wait for both local quiescence and IMM, or confirmed channel death.
  for (int mode = 0; mode < 3; ++mode) {
    Pool pool;
    BarexRuntime runtime(&pool);
    auto *comm = new BarexComm;
    auto holder = std::make_shared<XChannel>(XChannel{mode ? 4 : 0, {}});
    auto *channel = holder.get();
    runtime.channelComm[channel] = comm;
    comm->runtime = &runtime;
    comm->channel = channel;
    comm->recvChannel = holder;
    comm->channels.push_back(channel);
    BarexMr mr{};
    void *handle = &mr, *data = &mr, *request = nullptr;
    size_t size = 1;
    assert(barexIrecv(comm, 1, &data, &size, nullptr, &handle, nullptr,
                      &request) == flagcxSuccess);
    auto *req = static_cast<BarexRequest *>(request);
    Callback callback{&runtime};
    if (mode == 2)
      callback.OnImmRecvCall(channel, req->slot);
    auto late = std::move(channel->late);
    assert(!comm->activeCallbacks && comm->submissionStatus() == flagcxSystemError);
    int done = 0;
    busy = mode == 2;
    if (mode == 1)
      assert(barexCloseComm(comm) == flagcxInProgress);
    assert(barexTest(req, &done, nullptr) == flagcxSuccess && !done);
    assert(barexCloseComm(comm) == flagcxInProgress && !pool.released);
    if (mode != 2) {
      assert(destroyed == 1 && runtime.channelComm.empty());
      // No external channel access after Destroy, even if IMM arrives late.
      callback.OnImmRecvCall(channel, req->slot);
      assert(barexTest(req, &done, nullptr) == flagcxSuccess && !done);
      assert(!pool.released);
      holder.reset();  // SDK released the channel after asynchronous cleanup.
    } else {
      assert(!destroyed);
    }
    busy = false;
    assert(barexTest(req, &done, nullptr) == flagcxSystemError && done);
    assert(req->state == BAREX_REQ_FREE && pool.released == 1);
    assert(barexCloseComm(comm) == flagcxSuccess && pool.released == 1);
    if (late) late(flagcxSuccess);
    assert(pool.released == 1);
    destroyed = 0;
  }
  for (int mode = 1; mode < 4; ++mode) {
    BarexComm comm;
    XChannel channel{mode, {}};
    Pool pool;
    BarexRuntime runtime{&pool};
    comm.runtime = &runtime;
    comm.channel = &channel;
    BarexMr mr{};
    void *handle = &mr, *data = &mr, *request = &mr;
    size_t size = 1;
    auto rc = barexIrecv(&comm, 1, &data, &size, nullptr, &handle, nullptr, &request);
    if (mode == 1) {
      assert(rc == flagcxInProgress);
      assert(!request && !comm.recvSeq && comm.requests[0].state == BAREX_REQ_FREE);
    } else {
      assert(rc == flagcxSuccess && request == &comm.requests[0]);
      assert(comm.requests[0].state ==
             (mode == 3 ? BAREX_REQ_WAIT_CTS : BAREX_REQ_WAIT_IMM));
      if (mode == 3) {
        assert(!pool.released && comm.activeCallbacks == 1);
        channel.late(flagcxRemoteError);
        assert(comm.requests[0].state == BAREX_REQ_ERROR);
        assert(comm.submissionStatus() == flagcxRemoteError);
      }
    }
    assert(pool.released == 1 && !comm.activeCallbacks && !comm.activeSubmissions);
  }
  // An abandoned batch keeps its descriptor storage until every published
  // slot retires, even if the SDK holds its callback beyond retirement.
  for (bool retain : {false, true}) {
    BarexComm comm;
    XChannel lane{0, {}};
    auto *first = comm.allocRequest();
    auto *second = comm.allocRequest();
    auto data = std::make_shared<std::vector<int>>(2);
    std::weak_ptr<void> pinned = data;
    DoneCallback late;
    {
      flagcxBarexSubmission submission(&comm);
      BarexRequest *slots[] = {first, second};
      auto result = barexSubmit(&comm, slots, 2, &lane, [&](DoneCallback done) -> flagcxResult_t {
        late = done;
        throw std::bad_alloc();
      }, [=, &lane](flagcxResult_t status, BarexCompletion completion) {
        for (auto *req : {first, second})
          barexCompleteData(req, status, completion, data);
      });
      assert(result == flagcxSuccess);
    }
    data.reset();
    if (!retain) late = nullptr;
    assert(comm.activeCallbacks == (retain ? 1u : 0u) && !pinned.expired());
    int done = 0;
    busy = true;
    assert(barexTest(first, &done, nullptr) == flagcxSuccess && !done);
    busy = false;
    assert(barexTest(first, &done, nullptr) == flagcxSystemError && done);
    assert(!pinned.expired());
    assert(barexTest(second, &done, nullptr) == flagcxSystemError && done);
    assert(pinned.expired());
    if (retain) late(flagcxSuccess);
  }
  // A DEAD lane may retain the callback even after a failed submission.
  // Both Test and Close must be able to disarm it before the last copy dies.
  for (int mode = 0; mode < 3; ++mode) {
    auto *comm = new BarexComm;
    comm->isSend = true;
    XChannel lane{0, {}};
    auto *req = comm->allocRequest();
    {
      flagcxBarexSubmission submission(comm);
      assert(barexSubmitSingle(req, &lane, [&](DoneCallback cb) -> flagcxResult_t {
        lane.late = cb;
        if (mode != 2) throw std::bad_alloc();
        return flagcxSuccess;
      }) == flagcxSuccess);
    }
    assert(comm->activeCallbacks == 1);
    int done = 0;
    busy = true;
    assert(barexTest(req, &done, nullptr) == flagcxSuccess && !done);
    channelDead = true;
    if (mode == 0) {
      assert(barexTest(req, &done, nullptr) == flagcxSystemError && done);
      assert(comm->activeCallbacks == 0);
      assert(comm->allocRequest() == req);
      lane.late(flagcxSuccess);
      assert(req->state == BAREX_REQ_PENDING);
      barexReleaseRequest(req);
    }
    assert(barexCloseComm(comm) == flagcxSuccess);
    lane.late(flagcxSuccess);
    lane.late = nullptr;
    busy = false;
    channelDead = false;
  }
  // Channel death need not signal the callback condition variable.
  {
    auto *comm = new BarexComm;
    comm->isSend = true;
    XChannel lane{0, {}};
    auto *req = comm->allocRequest();
    {
      flagcxBarexSubmission submission(comm);
      assert(barexSubmitSingle(req, &lane, [&](DoneCallback cb) -> flagcxResult_t {
        lane.late = cb;
        throw std::bad_alloc();
      }) == flagcxSuccess);
    }
    busy = true;
    checkedLane = false;
    assert(barexCloseComm(comm) == flagcxInProgress && checkedLane);
    channelDead = true;
    assert(barexCloseComm(comm) == flagcxSuccess);
    lane.late(flagcxSystemError);
    busy = false;
    channelDead = false;
  }
  // A provider may drop a retained callback after throwing or even after
  // returning success. Close must wake, but cannot retire outstanding DMA.
  for (int round = 0; round < 100; ++round) {
    auto *comm = new BarexComm;
    comm->isSend = true;
    XChannel lane{0, {}};
    DoneCallback late;
    auto *req = comm->allocRequest();
    {
      flagcxBarexSubmission submission(comm);
      assert(barexSubmitSingle(req, &lane, [&](DoneCallback done) -> flagcxResult_t {
        late = done;
        if (round % 2) throw std::bad_alloc();
        return flagcxSuccess;
      }) == flagcxSuccess);
    }
    auto copy = late;
    late = nullptr;
    assert(comm->activeCallbacks == 1 && req->state == BAREX_REQ_PENDING);
    busy = true;
    std::thread closer([&] { assert(barexCloseComm(comm) == flagcxInProgress); });
    while (comm->state.load() != BAREX_COMM_CLOSING)
      std::this_thread::yield();
    copy = nullptr;
    closer.join();
    assert(!comm->activeCallbacks && req->state == BAREX_REQ_ABANDONED);
    int done = 0;
    assert(barexTest(req, &done, nullptr) == flagcxSuccess && !done);
    busy = false;
    throwDead = true;
    assert(barexTest(req, &done, nullptr) == flagcxSuccess && !done);
    throwDead = false;
    assert(barexTest(req, &done, nullptr) == flagcxSystemError && done);
    assert(req->state == BAREX_REQ_FREE);
    assert(barexCloseComm(comm) == flagcxSuccess);
  }
  for (int mode = 0; mode < 5; ++mode) {
    BarexComm comm;
    XChannel lane{0, {}};
    DoneCallback late;
    auto *req = comm.allocRequest();
    {
      flagcxBarexSubmission submission(&comm);
      flagcxBarexRequestGuard guard(req);
      auto result = barexSubmitSingle(req, &lane, [&](DoneCallback done) -> flagcxResult_t {
        if (mode == 0) throw std::bad_alloc();
        late = done;
        if (mode == 1) return flagcxInProgress;
        if (mode == 2) done(flagcxSuccess);
        if (mode == 2 || mode == 3) throw std::bad_alloc();
        return flagcxSuccess;
      });
      if (mode == 1) assert(result == flagcxInProgress);
      else {
        assert(result == flagcxSuccess);
        guard.publish();
      }
    }
    assert(comm.activeSubmissions == 0);
    assert(comm.activeCallbacks == (mode >= 3 ? 1u : 0u));
    if (!mode) {
      int done = 0;
      assert(barexTest(req, &done, nullptr) == flagcxSystemError && done);
    }
    if (mode <= 1) {
      assert(req->state == BAREX_REQ_FREE);
      if (mode == 1) {
        assert(comm.submissionStatus() == flagcxSuccess);
        assert(comm.allocRequest() == req);
        late(flagcxSuccess);
        assert(req->state == BAREX_REQ_PENDING);
      }
    } else {
      comm.beginClose();
      if (mode >= 3) {
        assert(req->state == BAREX_REQ_PENDING);
        late(flagcxSuccess);
      }
      comm.waitCallbacks();
      assert(req->state == (mode == 4 ? BAREX_REQ_DONE : BAREX_REQ_ERROR));
      barexReleaseRequest(req);
      late(flagcxSystemError);
      assert(req->state == BAREX_REQ_FREE);
    }
    assert(comm.activeCallbacks == 0);
  }
  BarexComm comm;
  comm.ctsPending[0] = {};
  try {
    BarexRequest *batch[] = {comm.allocRequest(), comm.allocRequest()};
    flagcxBarexRequestGuard guard(batch, 2);
    flagcxBarexCtsGuard send(&comm, comm.sendExpectedSeq++, true);
    throw std::bad_alloc();
  } catch (const std::bad_alloc &) {}
  assert(comm.sendExpectedSeq == 0 && comm.ctsPending.count(0));
  for (auto &req : comm.requests) assert(req.state == BAREX_REQ_FREE);
  Pool pool;
  BarexRuntime runtime{&pool};
  comm.runtime = &runtime;
  for (int i = 0; i < 2; ++i) {
    flagcxBarexCtsGuard recv(&comm, comm.recvSeq++, false);
    recv.buffer = pool.bytes[0];
  }
  assert(comm.recvSeq == 0 && pool.released == 2);
  assert(comm.submissionStatus() == flagcxSystemError);
}
""")

    def test_pointer_classification_retains_legacy_device_bit(self):
        adaptor = (ROOT / "flagcx/adaptor/device/ppu_adaptor.cc").read_text()
        production = (production_function(adaptor, "flagcxPpuAllocationInfo") + "\n" +
                      production_function(adaptor, "ppuAdaptorGetPointerType"))
        # 使用实际公共头和生产函数；仅模拟 HGGC 的两种属性布局。
        for modern in (0, 1):
            with self.subTest(modern=modern), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source = f"#define FLAGCX_HGGC_HAS_POINTER_TYPE {modern}\n" + r'''
#include <cassert>
#include <cstring>
#include "flagcx.h"
#include "flagcx_net.h"
enum hggcError_t { hggcSuccess, hggcErrorInvalidValue, hggcErrorUnknown };
enum hggcMemoryType { hggcMemoryTypeHost, hggcMemoryTypeDevice, hggcMemoryTypeManaged };
struct hggcPointerAttributes {
  int device;
#if FLAGCX_HGGC_HAS_POINTER_TYPE
  hggcMemoryType type;
#else
  hggcMemoryType memoryType;
  bool isManaged;
#endif
};
static hggcMemoryType memoryType;
static hggcError_t status = hggcSuccess;
static int queries, clears;
hggcError_t hggcPointerGetAttributes(hggcPointerAttributes *attrs, const void *) {
  ++queries;
  attrs->device = 3;
#if FLAGCX_HGGC_HAS_POINTER_TYPE
  attrs->type = memoryType;
#else
  attrs->memoryType = memoryType;
  attrs->isManaged = memoryType == hggcMemoryTypeManaged;
#endif
  return status;
}
hggcError_t hggcGetLastError() { ++clears; return hggcSuccess; }
''' + production + r'''
int main() {
  int value = 0, type = -1;
  assert(ppuAdaptorGetPointerType(nullptr, &type) == flagcxInvalidArgument);
  assert(ppuAdaptorGetPointerType(&value, nullptr) == flagcxInvalidArgument);
  assert(queries == 0);
  for (auto memory : {hggcMemoryTypeHost, hggcMemoryTypeDevice, hggcMemoryTypeManaged}) {
    memoryType = memory;
    assert(ppuAdaptorGetPointerType(&value, &type) == flagcxSuccess);
    assert(type == (memory == hggcMemoryTypeHost ? 0x1 : 0x2));
    int device = 99;
    assert(flagcxPpuAllocationInfo(&value, &type, &device) == flagcxSuccess);
    assert(device == (memory == hggcMemoryTypeDevice ? 3 : -1));
  }
  status = hggcErrorInvalidValue;
  assert(ppuAdaptorGetPointerType(&value, &type) == flagcxSuccess && type == FLAGCX_PTR_HOST);
  assert(clears == 1);
  status = hggcErrorUnknown;
  type = -1;
  assert(ppuAdaptorGetPointerType(&value, &type) == flagcxUnhandledDeviceError);
  assert(clears == 2 && type == -1);
}
'''
                source = '#include <initializer_list>\n' + source
                path = root / "pointer.cc"
                path.write_text(source)
                binary = root / "pointer"
                subprocess.run([CXX, "-std=c++17", "-Werror", "-I" + str(ROOT / "flagcx/include"),
                                "-I" + str(ROOT / "flagcx/core/include"), str(path), "-o", str(binary)],
                               check=True)
                subprocess.run([str(binary)], check=True)

    def test_native_adaptor_build_dependency_and_link_configuration(self):
        target = ROOT / "build/obj/flagcx/adaptor/device/ppu_adaptor.o"
        environment = {key: value for key, value in os.environ.items()
                       if not key.startswith("USE_") and key not in
                       ("CCL_HOME", "PCCL_HOME", "PPU_SDK_ROOT", "DEVICE_API_BACKEND")}
        result = subprocess.run(["make", "-B", "-n", "USE_PPU=1",
                                 "DEVICE_HOME=/opt/ppu",
                                 f"BUILDDIR={ROOT / 'build'}", str(target)],
                                cwd=ROOT, env=environment, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("CCL_INCLUDE=/usr/local/pccl/include", result.stdout)
        self.assertIn("tools/probe_hggc_sdk.py", result.stdout)
        self.assertIn("hggc_sdk_features.h", result.stdout)
        self.assertIn("-lhggc_wrapper -lhg_wrapper", result.stdout)
        self.assertNotIn("-lpccl", result.stdout)
        self.assertIn("DEVICE_INCLUDE=/opt/ppu/include", result.stdout)
        self.assertNotIn("-lcudart", result.stdout)
        self.assertNotIn("-lnccl", result.stdout)

    @unittest.skipUnless(shutil.which("ar"), "archive tool required")
    def test_sdk_probe_links_without_executing_and_rejects_missing_abi(self):
        spec = importlib.util.spec_from_file_location("probe_hggc", ROOT / "tools/probe_hggc_sdk.py")
        probe = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(probe)
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            # A runtime call would abort. The capability tool must only link.
            runtime_base = '#include <cstdlib>\n' + RUNTIME.replace("++mallocCalls;", "std::abort(); ++mallocCalls;")
            runtime = runtime_base + RUNTIME_TEMPLATES
            pccl = PCCL + "\n".join(
                f"inline pcclResult_t {name}({args}) {{ return pcclStatus; }}"
                for name, args in PCCL_SIGNATURES.items()
            )
            declared = set(re.findall(r"\b(\w+)\(", runtime + pccl + DRIVER))
            required_stubs = [name for name in probe.REQUIRED if name not in declared]
            (tmp / "hggc.h").write_text(DRIVER)
            (tmp / "pccl.h").write_text(pccl)
            (tmp / "empty.cc").write_text("int sdk_fixture_anchor = 0;\n")
            result = subprocess.run([CXX, "-c", str(tmp / "empty.cc"), "-o", str(tmp / "empty.o")],
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            for library in ("pccl", "hggc_wrapper", "hg_wrapper"):
                result = subprocess.run(["ar", "rcs", str(tmp / f"lib{library}.a"), str(tmp / "empty.o")],
                                        text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
            output = tmp / "hggc_sdk_features.h"
            command = [os.sys.executable, str(ROOT / "tools/probe_hggc_sdk.py"),
                       "--cxx", CXX,
                       "--include", str(tmp), "--library", str(tmp), "--output", str(output)]
            (tmp / "hggc_runtime.h").write_text(runtime + "\n".join(
                f"inline int {name}() {{ return 0; }}" for name in required_stubs
            ))
            result = subprocess.run(command, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("#define FLAGCX_HGGC_HAS_MANAGED 0", output.read_text())

            # Also accept public APIs exposed only as function templates,
            # forwarding to underlying runtime entry points.
            template_runtime = runtime_base
            templates = RUNTIME_TEMPLATES
            for name in ("hggcMalloc", "hggcHostAlloc", "hggcHostGetDevicePointer"):
                template_runtime = re.sub(r"\b" + name + r"(?=\()",
                                          "sdk_" + name, template_runtime)
                templates = templates.replace("return " + name + "(",
                                              "return sdk_" + name + "(")
            (tmp / "hggc_runtime.h").write_text(template_runtime + templates + "\n".join(
                f"inline int {name}() {{ return 0; }}" for name in required_stubs
            ))
            result = subprocess.run(command, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)

            # A pool-only overload cannot satisfy the current-pool contract.
            pool_only_runtime = re.sub(
                r"inline hggcError_t hggcMallocAsync\(void \*\*p, size_t, hggcStream_t stream\) \{.*?\n\}",
                "", runtime, count=1, flags=re.DOTALL,
            )
            output.unlink()
            (tmp / "hggc_runtime.h").write_text(pool_only_runtime + "\n".join(
                f"inline int {name}() {{ return 0; }}" for name in required_stubs
            ))
            result = subprocess.run(command, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("required interface compile/link check failed", result.stderr)
            self.assertIn("hggcMallocAsync", result.stderr)
            self.assertFalse(output.exists())

            # Removing a mandatory IPC entry point must stop configuration.
            (tmp / "hggc_runtime.h").write_text(runtime + "\n".join(
                f"inline int {name}() {{ return 0; }}"
                for name in required_stubs if name != "hggcIpcOpenMemHandle"
            ))
            result = subprocess.run(command, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("required interface compile/link check failed", result.stderr)
            self.assertIn("hggcIpcOpenMemHandle", result.stderr)
            self.assertFalse(output.exists())

            # A declaration without its library definition must fail linking,
            # including for the overloaded APIs checked using call expressions.
            missing_symbol_runtime = runtime.replace(
                "inline hggcError_t hggcHostGetDevicePointer(void **device, void *host, unsigned) {\n"
                "  *device = host; return hggcSuccess;\n}",
                "hggcError_t hggcHostGetDevicePointer(void **device, void *host, unsigned);",
            )
            (tmp / "hggc_runtime.h").write_text(missing_symbol_runtime + "\n".join(
                f"inline int {name}() {{ return 0; }}" for name in required_stubs
            ))
            result = subprocess.run(command, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("required interface compile/link check failed", result.stderr)
            self.assertIn("hggcHostGetDevicePointer", result.stderr)
            self.assertIn("undefined", result.stderr.lower())
            self.assertFalse(output.exists())


    def test_hggc_device_selection_always_binds_native_context(self):
        production = (ROOT / "flagcx/adaptor/device/ppu_adaptor.cc").read_text()
        start = production.index("flagcxResult_t ppuAdaptorSetDevice(int dev)")
        end = production.index("flagcxResult_t ppuAdaptorGetDevice(", start)
        source = '#include "ppu_adaptor.h"\n'
        source += r"""
static int nativeDevice = 2, selectCalls = 0;
static bool contextBound = false;
static hggcError_t selectResult = hggcSuccess;
static hggcError_t hggcSetDevice(int dev) {
  ++selectCalls;
  if (selectResult == hggcSuccess) {
    nativeDevice = dev;
    contextBound = true;
  }
  return selectResult;
}
"""
        source += production[start:end] + r"""
int main() {
  assert(ppuAdaptorSetDevice(2) == flagcxSuccess);
  assert(contextBound && selectCalls == 1);
  contextBound = false;
  assert(ppuAdaptorSetDevice(2) == flagcxSuccess);
  assert(contextBound && selectCalls == 2);
  assert(ppuAdaptorSetDevice(3) == flagcxSuccess);
  assert(selectCalls == 3 && nativeDevice == 3);
  nativeDevice = 2; // An application can switch devices outside FlagCX.
  assert(ppuAdaptorSetDevice(3) == flagcxSuccess);
  assert(selectCalls == 4 && nativeDevice == 3);
  selectResult = hggcErrorInvalidValue;
  contextBound = false;
  assert(ppuAdaptorSetDevice(3) == flagcxUnhandledDeviceError);
  assert(selectCalls == 5 && !contextBound);
  assert(ppuAdaptorSetDevice(-1) == flagcxUnhandledDeviceError);
  assert(selectCalls == 6 && nativeDevice == 3);
}
"""
        self.compile_and_run(source)



if __name__ == "__main__":
    if len(os.sys.argv) == 3 and os.sys.argv[1] == "--generate-contracts":
        Path(os.sys.argv[2]).mkdir(parents=True, exist_ok=True)
        generate_event_contracts(os.sys.argv[2])
        generate_native_contracts(os.sys.argv[2])
        generate_host_contracts(os.sys.argv[2])
    else:
        unittest.main()
