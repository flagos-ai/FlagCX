#!/usr/bin/env python3
"""Check real diagnostic publication and allocation lifetime with a mock MUSA runtime."""
import argparse
from pathlib import Path
import subprocess
import tempfile
import re


def launcher(source, name):
    match = re.search(r'\b' + name + r'\s*\([^;{}]*\)\s*\{', source)
    end, depth = match.end(), 1
    while depth:
        depth += (source[end] == '{') - (source[end] == '}')
        end += 1
    return re.sub(r'<<<.*?>>>', '', 'void ' + source[match.start():end], flags=re.S)


def check(root, cxx, sanitizer):
    with tempfile.TemporaryDirectory(prefix='flagcx-musa-debug-') as directory:
        out = Path(directory)
        (out / 'musa_runtime.h').write_text('''
#pragma once
#include <cstddef>
using musaStream_t = void *;
enum musaError_t { musaSuccess, musaErrorNotReady, musaErrorUnknown };
constexpr unsigned musaHostAllocMapped = 1;
musaError_t musaHostAlloc(void **, size_t, unsigned);
musaError_t musaHostGetDevicePointer(void **, void *, unsigned);
musaError_t musaFreeHost(void *);
musaError_t musaStreamQuery(musaStream_t);
musaError_t musaGetLastError();
const char *musaGetErrorString(musaError_t);
''')
        source = out / 'test.cpp'
        program = r'''
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <musa_runtime.h>
#define FLAGCX_DEVICE_INLINE_DECORATOR inline
int tid = 0, cta = 1, fences = 0;
#define FLAGCX_THREAD_IDX_X tid
#define FLAGCX_BLOCK_IDX_X cta
enum { flagcxDeviceMemoryOrderRelaxed, flagcxDeviceMemoryOrderRelease,
       flagcxDeviceMemoryOrderAcquire };
enum { flagcxFifoIdxConsumed=1, flagcxFifoIdxProduced=2,
       flagcxFifoIdxCompleted=3, flagcxFifoIdxTerminalStatus=4 };
struct MusaPlatform {};
template<class> struct PlatformTraits {
  struct Atomic {
    template<class T> static T load(T *p, int) { return *p; }
    template<class T> static void store(T *p, T v, int) { *p = v; }
  };
  struct Intrin { static void threadfenceSystem() { ++fences; } };
};
uint64_t fifo[6] = {0, 7, 11, 6, 0}, signals[128] = {}, shadows[128] = {};
struct flagcxDevComm {
  int getRank() const { return 3; }
  void *getFifoBuffer(int) const { return fifo; }
};
struct flagcxDevNet {
  int teamRank=0, nTeamRanks=2, barrierSignalBase=10, signalCount=64;
  uint64_t *signalBuffer=signals, *shadowBuffer=shadows;
  flagcxDevNet(const flagcxDevComm &, int) {}
  uint64_t readSignal(int) { return 55; }
  uint64_t *getSignalShadowPtr(int) { return &shadows[0]; }
};
#include "signal_debug.h"
int allocations=0, frees=0, queries=0;
void *lastAllocation=nullptr;
bool queryError=false;
musaError_t musaHostAlloc(void **p, size_t bytes, unsigned flags) {
  assert(flags == musaHostAllocMapped);
  assert(posix_memalign(p, 64, bytes) == 0);
  lastAllocation=*p; ++allocations; return musaSuccess;
}
musaError_t musaHostGetDevicePointer(void **p, void *host, unsigned) {
  *p=host; return musaSuccess;
}
musaError_t musaFreeHost(void *p) { ++frees; std::free(p); return musaSuccess; }
musaError_t musaStreamQuery(musaStream_t) {
  ++queries;
  if (queryError) return musaErrorUnknown;
  if (queries == 1) std::this_thread::sleep_for(std::chrono::milliseconds(1100));
  return queries == 1 ? musaErrorNotReady : musaSuccess;
}
musaError_t musaGetLastError() { return musaSuccess; }
const char *musaGetErrorString(musaError_t error) {
  return error == musaSuccess ? "success" : "mock stream error";
}
int main() {
  unsetenv("FLAGCX_TEST_SIGNAL_DEBUG");
  {
    FlagcxMusaSignalDebugCapture off("K11", 2, nullptr);
    assert(off.records() == nullptr && off.wait() == musaSuccess);
  }
  assert(allocations == 0 && queries == 0);
  setenv("FLAGCX_TEST_SIGNAL_DEBUG", "1", 1);
  {
    FlagcxMusaSignalDebugCapture capture("K11", 2, nullptr);
    auto *records=capture.records();
    flagcxDevComm comm;
    shadows[0]=7; signals[77]=14; shadows[77]=15;
    tid=1;
    flagcxMusaSignalDebugMark(records, comm, 1, 9, 12, 4);
    assert(records[1].sequence == 0 && fences == 0);
    tid=0;
    flagcxMusaSignalDebugMark(records, comm, 1, 9, 12, 4);
    assert(records[0].sequence == 0 && records[1].sequence == 2);
    auto *v=records[1].values;
    assert(v[DebugStage] == 4 && v[DebugRank] == 3 && v[DebugContext] == 1);
    assert(v[DebugSlot] == 9 && v[DebugTarget] == 12);
    assert(v[DebugSignal] == 55 && v[DebugShadow] == 7);
    assert(v[DebugProduced] == 11 && v[DebugConsumed] == 7 && v[DebugCompleted] == 6);
    assert(v[DebugTerminal] == 0 && v[DebugBarrierSlot] == 13);
    assert(v[DebugBarrierSignal] == 14 && v[DebugBarrierShadow] == 15);
    assert(capture.wait() == musaSuccess && queries == 2);
  }
  assert(allocations == 1 && frees == 1);
  {
    queries=2;
    flagcxDevComm comm;
    uint64_t result[144] = {};
    int verdict[4] = {};
    FakeFlagcxStream stream{nullptr};
    assert(launchKernelNetWaitSignalFlush(&comm, &stream, result, 100) == flagcxSuccess);
    launchKernelDevSignalStandaloneInterWorldS(&comm, verdict, &stream, 100);
    assert(kernelCalls == 2 && allocations == 3 && frees == 3);
  }
  queryError=true;
  {
    FlagcxMusaSignalDebugCapture failed("S20-inter", 2, nullptr);
    assert(failed.wait() == musaErrorUnknown);
  }
  // A failed stream may still have device writers. The mock can release it
  // after verifying that the real capture destructor retained the allocation.
  assert(allocations == 4 && frees == 3);
  std::free(lastAllocation);
}
'''
        wrappers = r'''
#define FLAGCX_DEVICE_CTA_COUNT 36
#define FLAGCX_DEVICE_THREADS_PER_CTA 128
#define FLAGCX_IR_GLOBAL_PTR
using flagcxDevComm_t = flagcxDevComm *;
struct FakeFlagcxStream { musaStream_t base; };
using flagcxStream_t = FakeFlagcxStream *;
enum flagcxResult_t { flagcxSuccess, flagcxInternalError, flagcxUnhandledDeviceError };
int kernelCalls=0;
void flagcxInterTestWaitSignalFlushKernel(flagcxDevComm, uint64_t *result,
    unsigned skew, FlagcxMusaSignalDebugRecord *records) {
  assert(result && skew == 100 && records); ++kernelCalls;
}
void kernelDevSignalStandaloneInterWorldS(const void *comm, int *result,
    unsigned skew, FlagcxMusaSignalDebugRecord *records) {
  assert(comm && result && skew == 100 && records); ++kernelCalls;
}
'''
        for filename, name in [('device_api.mu', 'launchKernelNetWaitSignalFlush'),
                               ('device_ir.mu', 'launchKernelDevSignalStandaloneInterWorldS')]:
            text = (root / 'test/kernel/musa' / filename).read_text()
            body = launcher(text, name)
            if filename == 'device_api.mu':
                body = body.replace('void ' + name, 'flagcxResult_t ' + name, 1)
            wrappers += body + '\n'
        source.write_text(program.replace('int main() {', wrappers + '\nint main() {'))
        binary = out / 'test'
        subprocess.run([cxx, '-std=c++17', '-Wall', '-Wextra', '-Werror',
                        *sanitizer, '-I' + str(out),
                        '-I' + str(root / 'test/kernel/musa'),
                        str(source), '-o', str(binary)], check=True)
        result = subprocess.run([str(binary)], check=True, capture_output=True,
                                text=True, timeout=10)
        for fragment in ['rank=3 cta=1 seq=2 phase=4 ctx=1 slot=9 target=12',
                         'produced:11,consumed:7,completed:6,terminal:0',
                         'barrier={slot:13,signal:14,shadow:15}',
                         'retaining mapped records after stream/launch error']:
            if fragment not in result.stderr:
                raise AssertionError('missing diagnostic: ' + fragment)
        print('MUSA debug capture: PASS (thread-0 publication, snapshots, off/error lifetime)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cxx', default='c++')
    parser.add_argument('--sanitize', action='store_true')
    args = parser.parse_args()
    sanitizer = ['-fsanitize=address,undefined', '-fno-omit-frame-pointer'] if args.sanitize else []
    check(Path(__file__).resolve().parents[3], args.cxx, sanitizer)
