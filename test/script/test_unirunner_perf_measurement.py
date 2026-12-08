"""Compile and exercise the actual suite helpers with CPU buffers and MPI stubs."""

from pathlib import Path
import json
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
CXX = shutil.which("c++")

HARNESS = r'''
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <stdexcept>
#include <vector>

constexpr int MPI_INT=1, MPI_BYTE=2, MPI_DOUBLE=3;
constexpr int MPI_MIN=1, MPI_SUM=2, MPI_COMM_WORLD=0;
#define MPI_IN_PLACE ((void*)1)
void MPI_Allreduce(void*, void*, int, int, int, int) {}
void MPI_Allgather(const void* src, int n, int type, void* dst, int, int, int) {
  if (type == MPI_DOUBLE) {
    for(int i=0;i<8;++i) static_cast<double*>(dst)[i]=*static_cast<const double*>(src)*(i+1);
  } else {
    for(int i=0;i<8;++i) memcpy(static_cast<char*>(dst)+n*i,src,n);
  }
}
void MPI_Barrier(int) {}
int broadcasts=0;
void MPI_Bcast(void*,int,int,int,int) { ++broadcasts; }
[[noreturn]] void perfAbort(const char* reason,const char*,int) { throw std::runtime_error(reason); }
#define PERF_CHECK(expr) do { if ((expr)!=0) throw std::runtime_error("device failure"); } while(0)
constexpr int flagcxFloat32=7, flagcxSum=0, flagcxCommunicatorHomo=1;
constexpr int flagcxMemcpyHostToDevice=1, flagcxMemcpyDeviceToHost=2, flagcxMemDevice=0;
constexpr int MAXCHANNELS=2, FLAGCX_MAX_CONNS=2, TRANSPORT_P2P=0, TRANSPORT_NET=2;
struct Proxy { bool initialized=false; int transport=0,netDev=0; };
struct Connector { Proxy proxyConn; };
struct Peer { Connector send[2],recv[2]; };
struct Channel { Peer** peers=nullptr; };
struct PeerInfo { uint64_t hostHash; };
struct flagcxNetProperties_t { char *name,*pciPath; int port; uint64_t guid; };
int topologyPrints=0,nicQueries=0,lastNetDev=-1;
int flagcxTopoPrint(void*) { ++topologyPrints; return 0; }
int properties(int netDev,void* p) {
  ++nicQueries;
  lastNetDev=netDev;
  static char name[]="mock_hca",pci[]="/sys/devices/pci0000:00/0000:01:00.0";
  *static_cast<flagcxNetProperties_t*>(p)={name,pci,1,123}; return 0;
}
struct NetAdaptor { int(*getProperties)(int,void*)=properties; } netAdaptor;
struct Hetero { Channel channels[2]; PeerInfo* peerInfo=nullptr;
  NetAdaptor* netAdaptor=nullptr; void* topoServer=nullptr; int netDev=0,node=0; };
struct Evidence { bool enabled=false; int runner=0,algorithm=0,operation=0; };
struct Comm { bool streamValueSupported=true; Evidence perfEvidence; int localRank=0,localRanks=8,commType=1,homoRanks=8; void* tuner=nullptr; Hetero* heteroComm=nullptr; };
bool rebuildResources=false;
int snapshotCalls=0;
int flagcxUniRunnerResourceSnapshot(Comm*,uint64_t counts[5],bool*ready,int*lanes){
 ++snapshotCalls;for(int i=0;i<5;++i)counts[i]=i+1;
 if(rebuildResources && snapshotCalls%2==0)++counts[0];
 *ready=true;*lanes=4;return 0;
}
int groupSnapshotCalls=0;
int flagcxUniRunnerGroupSnapshot(Comm*,uint64_t*counts,bool*ready,int*groups,int*ops){
 ++groupSnapshotCalls;for(int i=0;i<12;++i)counts[i]=i+1;
 *ready=true;*groups=28;*ops=56;return 0;
}
struct Device {
  int getDevice(int* value) { *value=0; return 0; }
  int deviceMemcpy(void* dst,void* src,size_t n,int,void*) { memcpy(dst,src,n); return 0; }
  int deviceMemset(void* dst,int value,size_t n,int,void*) { memset(dst,value,n); return 0; }
  int streamSynchronize(void*) { return 0; }
  int getDevicePciBusId(char* dst,int n,int) { snprintf(dst,n,"0000:00:00.0"); return 0; }
} device;
Device* deviceAdaptor=&device;
struct Timer { void reset(){} double elapsed(){return .008;} };
struct PerfContext {
  int worldSize=8,totalProcs=8,splitMask=0,datatype=flagcxFloat32,redOp=flagcxSum;
  size_t minBytes=65536,maxBytes=65536;
  int numIters=2,numWarmupIters=2,localRegister=0,proc=0;
  bool verifyData=true;
  Comm* comm;
  Device* devHandle=&device;
  void *hello,*sendbuff,*recvbuff,*stream=nullptr;
  Timer tim;
};
using PerfCollFn=void(*)(PerfContext&,size_t);
size_t mockFreeBytes=0;
int mockMemGetInfo(size_t* freeBytes,size_t* totalBytes) {
  *freeBytes=mockFreeBytes; *totalBytes=mockFreeBytes; return 0;
}
void* mockDlsym(void*,const char* name) {
  return strcmp(name,"cudaMemGetInfo")==0
      ? reinterpret_cast<void*>(&mockMemGetInfo) : nullptr;
}
#define dlsym mockDlsym
#include "perf_suite.h"
#undef dlsym

void checkMemoryPreflight() {
  PerfContext ctx;
  ctx.proc=1;
  const size_t send=65536,recv=65536,reserve=size_t{512}<<20;
  struct Case { const char *runner,*selector,*topology; bool scratch; };
  const Case cases[]={
      {"homo","-1",nullptr,false}, {"homo","-1","",false},
      {"uni","6",nullptr,false}, {"uni","6","",false},
      {"uni","6","plan.json",true},
      {"uni","2","plan.json",false}, {"uni","4","plan.json",false},
      {"uni","7","plan.json",false}, {"uni","8","plan.json",false}};
  for(const auto& test : cases) {
    setenv("FLAGCX_PERF_RUNNER",test.runner,1);
    setenv("FLAGCX_PERF_SELECTOR",test.selector,1);
    if(test.topology) setenv("FLAGCX_UNIRUNNER_TOPOLOGY_FILE",test.topology,1);
    else unsetenv("FLAGCX_UNIRUNNER_TOPOLOGY_FILE");
    auto check=[&](size_t available,bool expected) {
      mockFreeBytes=available;
      bool passed=true;
      try { perfSuiteMemoryCheck(ctx,send,recv,0); }
      catch(const std::runtime_error& error) {
        if(strcmp(error.what(),"insufficient free device memory for suite buffers")!=0) throw;
        passed=false;
      }
      assert(passed==expected);
    };
    const size_t required=send+recv+reserve+(test.scratch?send:0);
    check(send+recv+reserve,!test.scratch);
    check(required,true);
    check(required-1,false);
  }
  unsetenv("FLAGCX_UNIRUNNER_TOPOLOGY_FILE");
}

bool corrupt=false;
int collectiveCalls=0;
void collective(PerfContext& ctx,size_t count) {
  ++collectiveCalls;
  auto* output=static_cast<float*>(ctx.recvbuff);
  const bool ar=strcmp(getenv("FLAGCX_PERF_COLLECTIVE"),"allreduce")==0;
  if(ctx.comm->perfEvidence.enabled) {
    const bool uni=strcmp(getenv("FLAGCX_PERF_RUNNER"),"uni")==0;
    ctx.comm->perfEvidence.runner=uni?1:2;
    ctx.comm->perfEvidence.algorithm=uni?atoi(getenv("FLAGCX_PERF_SELECTOR")):-1;
    ctx.comm->perfEvidence.operation=ar?1:2;
  }
  for(size_t i=0;i<count;++i) {
    if(ar) {
      float value=0;
      for(int rank=0;rank<8;++rank) value+=perfSuiteInput(rank,i);
      output[i]=value;
    } else output[i]=perfSuiteInput(i/(count/8),i%(count/8));
  }
  if(corrupt) output[count-1]=-123;
}

int main() {
  checkMemoryPreflight();
  const std::vector<double> times={1,2,3,4,5,6,7,8};
  const auto stats=perfSuiteStats(times,uint64_t{4}<<30,1.75);
  assert(stats.maximum==8 && stats.minimum==1 && stats.mean==4.5);
  assert(std::abs(stats.algorithmBandwidth-4294967296.0/8/1e9)<1e-12);
  assert(std::abs(stats.busBandwidth/stats.algorithmBandwidth-1.75)<1e-12);
  for(double invalid : {0.,-1.,double(INFINITY),double(NAN)}) {
    bool rejected=false;
    try { perfSuiteStats({invalid},65536,.875); } catch(const std::invalid_argument&) { rejected=true; }
    assert(rejected);
  }
  setenv("FLAGCX_IB_HCA","=mlx5_0:1",1);
  assert(perfSuiteCounterSelected("/sys/class/infiniband/mlx5_0/ports/1/counters/port_xmit_data"));
  assert(!perfSuiteCounterSelected("/sys/class/infiniband/mlx5_01/ports/1/counters/port_xmit_data"));
  assert(!perfSuiteCounterSelected("/sys/class/infiniband/mlx5_0/ports/2/counters/port_xmit_data"));
  setenv("FLAGCX_IB_HCA","^shca",1);
  assert(!perfSuiteCounterSelected("/sys/class/infiniband/shca_0/ports/1/counters/port_rcv_data"));
  setenv("FLAGCX_IB_HCA","shca_0",1);
  setenv("FLAGCX_PERF_PROBE_HCAS","=shca_0:1,shca_3:1",1);
  assert(perfSuiteCounterSelected("/sys/class/infiniband/shca_3/ports/1/counters/port_rcv_data"));
  assert(!perfSuiteCounterSelected("/sys/class/infiniband/shca_2/ports/1/counters/port_rcv_data"));
  assert(!perfSuiteCounterSelected("/sys/class/infiniband/shca_3/ports/2/counters/port_rcv_data"));
  unsetenv("FLAGCX_PERF_PROBE_HCAS");
  unsetenv("FLAGCX_IB_HCA");
  // Diagnostics are opt-in and neither native nor non-leaders print a
  // FlagCX topology as if it were native SDK evidence.
  Comm diagnosticComm;
  Hetero hetero;
  hetero.topoServer=&hetero; hetero.netAdaptor=&netAdaptor; hetero.netDev=2;
  Peer networkPeer;
  networkPeer.send[0].proxyConn.initialized=true;
  networkPeer.send[0].proxyConn.transport=TRANSPORT_NET;
  networkPeer.send[0].proxyConn.netDev=3;
  // Recv records its selected listener independently of comm.netDev.
  networkPeer.recv[0].proxyConn.netDev=4;
  networkPeer.recv[0].proxyConn.initialized=true;
  networkPeer.recv[0].proxyConn.transport=TRANSPORT_NET;
  Peer* peers[8]={}; peers[1]=&networkPeer;
  hetero.channels[0].peers=peers;
  diagnosticComm.heteroComm=&hetero;
  PerfContext diagnosticCtx; diagnosticCtx.comm=&diagnosticComm;
  setenv("FLAGCX_PERF_RUNNER","uni",1);
  perfSuiteInfoTopology(diagnosticCtx); perfSuiteInfoNics(diagnosticCtx);
  assert(topologyPrints==0 && nicQueries==0);
  setenv("FLAGCX_PERF_INFO_DIAGNOSTIC","1",1);
  perfSuiteInfoTopology(diagnosticCtx); perfSuiteInfoNics(diagnosticCtx);
  assert(topologyPrints==1 && nicQueries==3 && lastNetDev==3);
  diagnosticCtx.proc=4; hetero.node=1;
  perfSuiteInfoTopology(diagnosticCtx);
  assert(topologyPrints==2); // The second logical node is covered too.
  diagnosticComm.localRank=1;
  perfSuiteInfoTopology(diagnosticCtx);
  assert(topologyPrints==2);
  setenv("FLAGCX_PERF_RUNNER","homo",1);
  perfSuiteInfoTopology(diagnosticCtx); perfSuiteInfoNics(diagnosticCtx);
  assert(topologyPrints==2 && nicQueries==3);
  unsetenv("FLAGCX_PERF_INFO_DIAGNOSTIC");
  setenv("FLAGCX_PERF_SUITE","1",1);
  setenv("FLAGCX_PERF_RUNNER","homo",1);
  setenv("FLAGCX_PERF_SELECTOR","-1",1);
  setenv("FLAGCX_PERF_TOPOLOGY","intra",1);
  Comm comm;
  PerfContext ctx;
  ctx.comm=&comm;
  ctx.hello=malloc(ctx.maxBytes);
  ctx.sendbuff=malloc(ctx.maxBytes);
  ctx.recvbuff=malloc(ctx.maxBytes);
  for(const char* operation : {"allreduce","allgather"}) {
    setenv("FLAGCX_PERF_COLLECTIVE",operation,1);
    perfSuiteBenchmark(ctx,collective);
    assert(!comm.perfEvidence.enabled);
    corrupt=true;
    bool rejected=false;
    try { perfSuiteBenchmark(ctx,collective); } catch(const std::runtime_error&) { rejected=true; }
    assert(rejected);
    corrupt=false;
  }
  setenv("FLAGCX_PERF_TOPOLOGY","simulated-2x4",1);
  setenv("FLAGCX_PERF_NATIVE_PROBE","unavailable",1);
  const int callsBefore=collectiveCalls;
  const std::string missingProbe=perfSuiteNativeProbe(ctx,collective);
  printf("FLAGCX_PERF_TEST_PROBE %s\n",missingProbe.c_str());
  assert(missingProbe.find("UNAVAILABLE")!=std::string::npos);
  assert(missingProbe.find("No readable native port data counters")!=std::string::npos);
  assert(collectiveCalls==callsBefore && broadcasts==1);
  // A nonexistent selection makes this deterministic even on IB-equipped hosts.
  setenv("FLAGCX_PERF_NATIVE_PROBE","sysfs_ib_port_data",1);
  setenv("FLAGCX_PERF_PROBE_HCAS","=flagcx_nonexistent_test_hca:1",1);
  assert(perfSuiteNativeProbe(ctx,collective).find("UNAVAILABLE")!=std::string::npos);
  ctx.proc=1;
  assert(perfSuiteNativeProbe(ctx,collective)=="{}");
  assert(collectiveCalls==callsBefore && broadcasts==3);
  ctx.proc=0;
  unsetenv("FLAGCX_PERF_PROBE_HCAS");
  setenv("FLAGCX_PERF_TOPOLOGY","intra",1);
  setenv("FLAGCX_PERF_RUNNER","uni",1);
  setenv("FLAGCX_PERF_SELECTOR","6",1);
  setenv("FLAGCX_PERF_COLLECTIVE","allreduce",1);
  setenv("FLAGCX_UNIRUNNER_TOPOLOGY_FILE","plan.json",1);
  Hetero localHetero;Peer localPeer;Peer* localPeers[8]={};localPeers[1]=&localPeer;
  localPeer.send[0].proxyConn.initialized=true;
  localPeer.send[0].proxyConn.transport=TRANSPORT_P2P;
  PeerInfo localInfo[8]={};localHetero.peerInfo=localInfo;
  localHetero.channels[0].peers=localPeers;comm.heteroComm=&localHetero;
  ctx.numWarmupIters=20;
  snapshotCalls=0;
  perfSuiteBenchmark(ctx,collective);
  assert(snapshotCalls==2);
  rebuildResources=true;bool rejectedRebuild=false;
  try { perfSuiteBenchmark(ctx,collective); }
  catch(const std::runtime_error& error) {
    rejectedRebuild=strcmp(error.what(),"UniRunner rebuilt DAG resources during measurement")==0;
  }
  assert(rejectedRebuild);
  unsetenv("FLAGCX_UNIRUNNER_TOPOLOGY_FILE");
  // Exercise the rank-owned input chunk used by RingAG's AllReduce API.
  setenv("FLAGCX_PERF_SELECTOR","4",1);
  ctx.proc=5;
  perfSuiteInitialize(ctx);
  auto* input=static_cast<float*>(ctx.sendbuff);
  const size_t chunk=ctx.maxBytes/4/8;
  for(size_t i=0;i<chunk;++i) assert(input[5*chunk+i]==perfSuiteInput(5,i));
  free(ctx.hello); free(ctx.sendbuff); free(ctx.recvbuff);
}
'''


DEBUG_HARNESS = r'''#include "debug.h"
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#ifndef SYS_gettid
#define SYS_gettid SYS_getpid
#endif
int environmentReads=0;
const char* flagcxGetEnv(const char* name) { ++environmentReads; return getenv(name); }
flagcxResult_t getHostName(char* name,int length,char) { snprintf(name,length,"cpu-test"); return flagcxSuccess; }
#include "flagcx/service/debug.cc"
int main() {
  setenv("FLAGCX_DEBUG","NONE",1);
  setenv("FLAGCX_DEBUG_FILE","should-not-exist.log",1);
  flagcxDebugInit();
  assert(flagcxDebugLevel==FLAGCX_LOG_NONE);
  const int reads=environmentReads;
  setenv("FLAGCX_DEBUG","INFO",1);
  for(int i=0;i<100;++i)
    flagcxDebugLog(FLAGCX_LOG_INFO,FLAGCX_INIT,"test",1,"must stay silent");
  flagcxDebugInit();
  assert(environmentReads==reads && flagcxDebugLevel==FLAGCX_LOG_NONE);
  flagcxDebugLog(FLAGCX_LOG_WARN,FLAGCX_INIT,"test",1,"necessary last error %d",7);
  assert(strcmp(flagcxLastError,"necessary last error 7")==0);
  assert(access("should-not-exist.log",F_OK)!=0);
}
'''


@unittest.skipUnless(CXX, "C++ compiler required")
class UniRunnerPerfMeasurementTest(unittest.TestCase):
    def test_actual_topology_helper_with_cpu_sdk_and_mpi_stubs(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "flagcx.h").write_text(r'''#pragma once
#include <cstdio>
#include <cstdlib>
constexpr int flagcxSuccess=0;
inline int count(int* n){*n=getenv("MOCK_GPU_COUNT")?atoi(getenv("MOCK_GPU_COUNT")):8;return 0;}
inline int setDevice(int){return 0;}
struct Handle{int(*getDeviceCount)(int*)=count;int(*setDevice)(int)=::setDevice;};
using flagcxDeviceHandle_t=Handle*;
inline int flagcxDeviceHandleInit(Handle** h){*h=new Handle;return 0;}
inline int flagcxDeviceHandleFree(Handle* h){delete h;return 0;}
''')
            (directory / "adaptor.h").write_text(r'''#pragma once
#include "flagcx.h"
inline int pci(char* output,int size,int device){snprintf(output,size,"0000:%02x:00.0",device);return 0;}
struct Adaptor{int(*getDevicePciBusId)(char*,int,int)=pci;} adaptor;
Adaptor* deviceAdaptor=&adaptor;
''')
            (directory / "mpi.h").write_text(r'''#pragma once
constexpr int MPI_SUCCESS=0,MPI_COMM_WORLD=0;
inline int MPI_Init(int*,char***){return 0;}
inline int MPI_Comm_rank(int,int* rank){*rank=0;return 0;}
inline int MPI_Comm_size(int,int* size){*size=8;return 0;}
inline int MPI_Barrier(int){return 0;}
inline int MPI_Abort(int,int){return 1;}
inline int MPI_Finalize(){return 0;}
''')
            binary = directory / "topology"
            result = subprocess.run([CXX, "-std=c++11", "-I", str(directory),
                                     str(ROOT / "test/perf/host_api/unirunner_perf_topology.cpp"), "-o", str(binary)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            result = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            inventory = json.loads(result.stdout.split(" ", 1)[1])
            self.assertEqual([d["ordinal"] for d in inventory["devices"]], list(range(8)))
            self.assertEqual(len({d["pci"] for d in inventory["devices"]}), 8)
            result = subprocess.run([str(binary), "--mpi"], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout.split(" ", 1)[1])["ranks"], 8)
            import os
            result = subprocess.run([str(binary)], env={**os.environ, "MOCK_GPU_COUNT": "7"}, capture_output=True)
            self.assertNotEqual(result.returncode, 0)

    def test_none_debug_level_is_cached_and_emits_no_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "core.h").write_text('#include "debug.h"\n#include <unistd.h>\n')
            (directory / "flagcx_net.h").write_text("")
            (directory / "param.h").write_text('#define FLAGCX_PARAM(name, env, value) inline int flagcxParam##name(){return value;}\n')
            source = directory / "debug_test.cc"
            source.write_text(DEBUG_HARNESS)
            result = subprocess.run([CXX, "-std=c++11", "-pthread", "-I", str(directory), "-I", str(ROOT),
                                     "-I", str(ROOT / "flagcx/service/include"), "-I", str(ROOT / "flagcx/include"),
                                     str(source), "-o", str(directory / "debug-test")], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            result = subprocess.run([str(directory / "debug-test")], cwd=directory, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, "")
            self.assertFalse((directory / "should-not-exist.log").exists())

    def test_real_measurement_helpers_with_cpu_devices(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "utils.h").write_text("inline uint64_t getHostHash(){return 42;}\n")
            for header in ("adaptor.h", "comm.h", "global_comm.h", "flagcx_kernel_internal.h", "perf_common.h", "transport.h", "net.h", "topo.h"):
                (directory / header).write_text("#pragma once\n")
            source = directory / "measure.cpp"
            source.write_text(HARNESS)
            binary = directory / "measure"
            command = [CXX, "-std=c++17", "-idirafter", str(ROOT/"flagcx/core/include"), "-Wall", "-Wextra", "-I", str(directory),
                       "-I", str(ROOT / "test/include"), str(source), "-o", str(binary)]
            if sys.platform.startswith("linux"):
                command.append("-ldl")
            compiled = subprocess.run(command,
                                      capture_output=True, text=True)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            result = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.count("FLAGCX_PERF_RESULT "), 3)
            self.assertIn('"bus_factor":1.75', result.stdout)
            self.assertIn('"bus_factor":0.875', result.stdout)
            self.assertEqual(result.stdout.count("Comm size:"), 3)
            self.assertIn('scope=connector peer=1 channel=0 connection=0 direction=send netDev=3 hca=mock_hca', result.stdout)
            self.assertIn('scope=connector peer=1 channel=0 connection=0 direction=recv netDev=4 hca=mock_hca', result.stdout)
            self.assertNotIn('direction=recv netDev=0', result.stdout)
            probe = json.loads(next(line.split(" ", 1)[1] for line in result.stdout.splitlines()
                                    if line.startswith("FLAGCX_PERF_TEST_PROBE ")))
            self.assertEqual(probe["status"], "UNAVAILABLE")
            self.assertEqual(probe["comm_bytes"], 65536)
            self.assertIs(probe["readable"], False)
            self.assertEqual(probe["counters"], [])
            records = [json.loads(line.split(" ", 1)[1]) for line in result.stdout.splitlines() if line.startswith("FLAGCX_PERF_RESULT ")]
            for record in records[:2]:
                self.assertEqual(record["schema_version"], 2)
                self.assertEqual(record["actual_runner"], "homo")
                self.assertEqual(record["actual_algorithm"], -1)
                self.assertEqual(record["evidence_phase"], "warmup")
                self.assertTrue(record["evidence_agreed"])
                self.assertEqual(record["native_probe"], {"status": "NOT_REQUIRED", "scope": "node_mapping"})
            prepared = records[2]
            self.assertEqual(prepared["actual_runner"], "uni")
            self.assertEqual(prepared["actual_algorithm"], 6)
            self.assertEqual(prepared["resource_reuse"], {
                "ready": True, "ranks": 8, "lanes": 4,
                "before": [1, 2, 3, 4, 5], "after": [1, 2, 3, 4, 5]})
            self.assertGreater(prepared["first_call_seconds"], 0)
            self.assertGreaterEqual(prepared["warmup_seconds"], prepared["first_call_seconds"])


if __name__ == "__main__":
    unittest.main()
