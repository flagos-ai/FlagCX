"""Run the real event adaptor and diagnostic helper against SDK call shims."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from test_musa_unirunner import function


ROOT = Path(__file__).resolve().parents[2]
CXX = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")


@unittest.skipUnless(CXX, "C++ compiler required")
class MusaEventDiagnosticsTest(unittest.TestCase):
    def test_native_identity_context_and_query_throttle_preserve_sdk_results(self):
        source = (ROOT / "flagcx/adaptor/device/musa_adaptor.cc").read_text()
        actual = "static void " + function(source, "traceMusaObject")
        for name in ("musaAdaptorEventCreate", "musaAdaptorEventRecord",
                     "musaAdaptorEventQuery", "musaAdaptorEventDestroy",
                     "musaAdaptorStreamWaitEvent"):
            actual += "\nflagcxResult_t " + function(source, name)
        prelude = r'''
#include "flagcx.h"
#include <cassert>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
using musaError_t=int;
using musaError=int;
using MUresult=int;
using MUcontext=void *;
constexpr int musaSuccess=0, musaErrorNotReady=34;
constexpr unsigned musaEventDefault=0, musaEventDisableTiming=2, musaEventRecordDefault=0;
constexpr unsigned musaEventWaitDefault=0;
struct flagcxEvent { void *base; };
struct flagcxStream { void *base; };
static int flagcxDebugLevel=5;
static uint64_t flagcxDebugMask=~uint64_t(0);
constexpr int FLAGCX_LOG_TRACE=5, FLAGCX_ALL=-1;
static std::vector<std::string> logs;
static int creates=0,records=0,queries=0,destroys=0,deviceCalls=0,contextCalls=0;
static int waits=0, waitResult=0;
static int createResult=0,recordResult=0,queryResult=34,destroyResult=0;
static bool getterFailure=false;
const char *flagcxGetEnv(const char *key) { return std::getenv(key); }
static void trace(unsigned long, const char *format, ...) {
  char line[2048]; va_list args; va_start(args,format);
  vsnprintf(line,sizeof(line),format,args); va_end(args); logs.emplace_back(line);
}
#define TRACE trace
static int musaGetDevice(int *device) {
  ++deviceCalls; if (getterFailure) return 9; *device=3; return 0;
}
static int muCtxGetCurrent(void **context) {
  ++contextCalls; if (getterFailure) return 8; *context=reinterpret_cast<void *>(0xcafe); return 0;
}
static int musaEventCreateWithFlags(void **event, unsigned flags) {
  assert(flags==musaEventDisableTiming); ++creates;
  *event=reinterpret_cast<void *>(0x2000+creates*16); return createResult;
}
static int musaEventRecordWithFlags(void *, void *stream=nullptr, unsigned flags=0) {
  assert(stream==nullptr || stream==reinterpret_cast<void *>(0x1234));
  assert(flags==musaEventRecordDefault); ++records; return recordResult;
}
static int musaEventQuery(void *) { ++queries; return queryResult; }
static int musaStreamWaitEvent(void *stream, void *event, unsigned flags) {
  assert(stream==reinterpret_cast<void *>(0x1234) && event!=nullptr);
  assert(flags==musaEventWaitDefault); ++waits;
  if (std::strcmp(std::getenv("FLAGCX_STREAM_VALUE_DIAGNOSTICS"),"1")==0)
    assert(logs.back().find("api=stream-wait-event-enter")!=std::string::npos);
  return waitResult;
}
static int musaEventDestroy(void *) { ++destroys; return destroyResult; }
static void traceMusaQueryError(const char *,const void *,const void *,int) {}
'''
        checks = r'''
static bool has(const std::string &text) {
  for (const auto &line:logs) if (line.find(text)!=std::string::npos) return true;
  return false;
}
int main() {
  setenv("FLAGCX_STREAM_VALUE_DIAGNOSTICS","0",1);
  flagcxEvent_t event=nullptr;
  assert(musaAdaptorEventCreate(&event,flagcxEventDisableTiming)==flagcxSuccess);
  flagcxStream stream{reinterpret_cast<void *>(0x1234)};
  assert(musaAdaptorStreamWaitEvent(&stream,event)==flagcxSuccess && waits==1);
  assert(logs.empty() && deviceCalls==0 && contextCalls==0);
  setenv("FLAGCX_STREAM_VALUE_DIAGNOSTICS","1",1);
  assert(musaAdaptorStreamWaitEvent(&stream,event)==flagcxSuccess && waits==2);
  assert(logs.back().find("api=stream-wait-event-return")!=std::string::npos);
  waitResult=12;
  assert(musaAdaptorStreamWaitEvent(&stream,event)==flagcxUnhandledDeviceError && waits==3);
  assert(logs.back().find("native_result=12")!=std::string::npos);
  waitResult=0;
  const size_t beforeNull=logs.size();
  assert(musaAdaptorStreamWaitEvent(nullptr,event)==flagcxSuccess);
  assert(musaAdaptorStreamWaitEvent(&stream,nullptr)==flagcxSuccess);
  assert(waits==3 && logs.size()==beforeNull);
  assert(musaAdaptorEventRecord(event,&stream)==flagcxSuccess);
  assert(has("api=event-record") && has("native_handle=0x2010") &&
         has("native_stream=0x1234") && has("device=3") && has("context=0xcafe"));
  assert(records==1);
  assert(musaAdaptorEventQuery(event)==flagcxInProgress);
  const size_t before=logs.size();
  const int getters=deviceCalls;
  for(int i=0;i<100;++i) assert(musaAdaptorEventQuery(event)==flagcxInProgress);
  assert(queries==101 && logs.size()==before && deviceCalls==getters);
  queryResult=0;
  assert(musaAdaptorEventQuery(event)==flagcxSuccess);
  assert(logs.size()==before+1 && has("native_result=0"));
  getterFailure=true; recordResult=12;
  assert(musaAdaptorEventRecord(event,&stream)==flagcxUnhandledDeviceError);
  assert(records==2 && has("device_result=9") && has("context_result=8"));
  recordResult=0;
  assert(musaAdaptorEventRecord(event,nullptr)==flagcxSuccess);
  assert(records==3); // Getter failures do not replace native operation status.
  destroyResult=12;
  assert(musaAdaptorEventDestroy(event)==flagcxUnhandledDeviceError);
  destroyResult=0;
  assert(musaAdaptorEventDestroy(event)==flagcxSuccess && destroys==2);
  createResult=12;
  assert(musaAdaptorEventCreate(&event,flagcxEventDisableTiming)==flagcxUnhandledDeviceError);
  assert(event==nullptr && creates==2);
}
'''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            cpp = path / "events.cpp"
            cpp.write_text(prelude + actual + checks)
            result = subprocess.run(
                [CXX, "-std=c++17", f"-I{ROOT / 'flagcx/include'}", str(cpp),
                 "-o", str(path / "events")],
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            result = subprocess.run([str(path / "events")], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
