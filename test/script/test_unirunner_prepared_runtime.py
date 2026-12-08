"""Exercise production cache/lifetime/stream helpers with a CPU adaptor."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]

HARNESS = r'''
#ifdef __APPLE__
typedef struct { unsigned long bits[16]; } cpu_set_t;
#endif
#include "uni_runner_prepared.h"
#include "proxy.h"
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <set>
#include <vector>
#undef TRACE
#undef WARN
#define TRACE(...) do{}while(0)
#define WARN(...) do{}while(0)
#undef FLAGCXCHECK
#define FLAGCXCHECK(expr) do{auto result=(expr);if(result!=flagcxSuccess && result!=flagcxInProgress)return result;}while(0)
std::set<void*> streams,events,memory;
std::vector<std::pair<void*,void*>> waits,records;
void* failSync=nullptr;
flagcxResult_t syncFailure=flagcxSystemError;
int materializations=0,allocations=0;
int fifoAllocations=0,occupancyQueries=0;
bool failAlias=false;
flagcxResult_t setDevice(int){return flagcxSuccess;}
flagcxResult_t createStream(flagcxStream_t*p){*p=(flagcxStream_t)malloc(1);streams.insert(*p);return flagcxSuccess;}
flagcxResult_t destroyStream(flagcxStream_t p){assert(streams.erase(p)==1);free(p);return flagcxSuccess;}
flagcxResult_t syncStream(flagcxStream_t p){return p==failSync&&p!=nullptr?syncFailure:flagcxSuccess;}
flagcxResult_t createEvent(flagcxEvent_t*p,flagcxEventType_t){*p=(flagcxEvent_t)malloc(1);events.insert(*p);return flagcxSuccess;}
flagcxResult_t destroyEvent(flagcxEvent_t p){assert(events.erase(p)==1);free(p);return flagcxSuccess;}
flagcxResult_t recordEvent(flagcxEvent_t e,flagcxStream_t s){assert(events.count(e));records.push_back({e,s});return flagcxSuccess;}
flagcxResult_t waitEvent(flagcxStream_t s,flagcxEvent_t e){assert(events.count(e));waits.push_back({s,e});return flagcxSuccess;}
flagcxResult_t alloc(void**p,size_t n,flagcxMemType_t,flagcxStream_t){*p=malloc(n?n:1);memory.insert(*p);++allocations;return flagcxSuccess;}
flagcxResult_t release(void*p,flagcxMemType_t,flagcxStream_t){assert(memory.erase(p)==1);free(p);return flagcxSuccess;}
flagcxDeviceAdaptor adaptor{};
flagcxDeviceAdaptor*deviceAdaptor=&adaptor;
flagcxResult_t flagcxFifo::flagcxRedFifoDestroy(){if(buffer){free(buffer);buffer=nullptr;}return flagcxSuccess;}
flagcxResult_t flagcxFifo::flagcxRedFifoInit(size_t count){
 buffer=(uint64_t*)calloc(1,flagcxFifoIdxData*sizeof(uint64_t)+count*sizeof(flagcxReduceTrigger));
 buffer[flagcxFifoIdxCapacity]=count;++fifoAllocations;return flagcxSuccess;
}
flagcxResult_t flagcxFifo::flagcxIpcFifoDestroy(){return flagcxRedFifoDestroy();}
flagcxResult_t alias(void**device,void*host){*device=failAlias?nullptr:host;return failAlias?flagcxSystemError:flagcxSuccess;}
flagcxResult_t flagcxGetStaticReduceKernelMaxExecutorBlocks(size_t,size_t*blocks){++occupancyQueries;*blocks=8;return flagcxSuccess;}
flagcxResult_t resolveUniRunnerStaticExecutorSchedule(const uniRunnerDagExecutionPlan*plan,size_t,size_t,size_t,size_t,
 uniRunnerStaticExecutorSchedule*schedule){schedule->numRedTasks=plan->numRedTasks;schedule->numRedBlocks=2;return flagcxSuccess;}
flagcxResult_t populateUniRunnerStaticRedTriggers(uniRunnerDagNode*,size_t,const uniRunnerDagExecutionPlan*,void*const*,
 size_t,flagcxReduceTrigger*triggers,size_t count,size_t*out,size_t*net){
 const auto*bytes=reinterpret_cast<const unsigned char*>(triggers);
 for(size_t i=0;i<count*sizeof(flagcxReduceTrigger);++i)assert(bytes[i]==0);
 memset(triggers,0x5a,count*sizeof(flagcxReduceTrigger));*out=count;if(net)*net=0;return flagcxSuccess;}
flagcxResult_t flagcxProxyScratchReady(flagcxHeteroComm_t){return flagcxSuccess;}
static flagcxResult_t releaseUniRunnerIpcRingInvocation(flagcxUniRunnerState*){return flagcxSuccess;}
void destroyUniRunnerDagExecutionPlan(uniRunnerDagExecutionPlan*p){*p={};}
flagcxResult_t loadUniRunnerDagBuilderConfig(uint64_t*s,uint64_t*r,uint64_t*b){*s=4;*r=1;*b=1024;return flagcxSuccess;}
flagcxResult_t loadUniRunnerLaunchConfig(uint64_t*t,uint64_t*b,uint64_t*i){*t=512;*b=64;*i=0;return flagcxSuccess;}
static flagcxResult_t initUniRunnerImpl(flagcxComm_t c,flagcxStream_t caller,bool*started){
 *started=true;auto&s=c->heteroComm->proxyState->uniRunnerState;
 s.fifo=new flagcxFifo();s.ipcFifo=new flagcxFifo();s.ipcCommStream=caller;
 createStream(&s.redStream);createStream(&s.cpyStream);
 loadUniRunnerDagBuilderConfig(&s.uniRunnerNSlices,&s.uniRunnerNRedSlices,&s.uniRunnerRedSliceSize);
 loadUniRunnerLaunchConfig(&s.uniRunnerMaxThreads,&s.uniRunnerMaxBlocks,&s.uniRunnerNIpcBlocks);
 return flagcxSuccess;
}
std::shared_ptr<uniRunnerCompiledDagTemplate> compiled(new uniRunnerCompiledDagTemplate());
size_t getUniRunnerDagPatternHash(const uniRunnerDagCacheKey&){return 1;}
static bool uniRunnerDagCacheKeysEqual(const uniRunnerDagCacheKey&a,const uniRunnerDagCacheKey&b){
 return a.algoHash==b.algoHash && a.count==b.count;}
static bool findUniRunnerCompiledDagTemplate(size_t,const uniRunnerDagCacheKey&,
 std::shared_ptr<const uniRunnerCompiledDagTemplate>*out){*out=compiled;return true;}
static flagcxResult_t loadUniRunnerDagFromCacheDir(size_t,int){return flagcxSuccess;}
flagcxResult_t materializeUniRunnerDagTemplate(flagcxUniRunnerState*s,const uniRunnerDagTemplate&,
 const uniRunnerDagRuntimeBindings&b){
 ++materializations;s->numDagNodes=2;s->dagNodes=(uniRunnerDagNode*)calloc(2,sizeof(uniRunnerDagNode));
 for(int i=0;i<2;++i){auto&n=s->dagNodes[i];n.nodeIdx=i;n.nodeType=uniRunnerDagNodeTypeP2p;
 n.nodeData.p2p.numOps=1;n.nodeData.p2p.ops=(uniRunnerP2pOpData*)calloc(1,sizeof(uniRunnerP2pOpData));
 n.nodeData.p2p.ops[0].channelId=i+1;n.nodeData.p2p.ops[0].addr=const_cast<void*>(b.inputBase);}
 return flagcxSuccess;
}
static flagcxResult_t bindUniRunnerCompiledDagPlan(const uniRunnerCompiledDagTemplate&,uniRunnerDagExecutionPlan*p){
 static const int order[]={0,1};p->numNodes=2;p->numHostNodes=2;p->staticValidated=true;p->topoOrder=order;return flagcxSuccess;}
static flagcxResult_t cleanupDagScheduler(flagcxUniRunnerState*);
'''

MAIN = r'''
int main(){
 adaptor.streamCreate=createStream;adaptor.streamDestroy=destroyStream;adaptor.streamSynchronize=syncStream;
 adaptor.eventCreate=createEvent;adaptor.eventDestroy=destroyEvent;adaptor.eventRecord=recordEvent;
 adaptor.streamWaitEvent=waitEvent;adaptor.deviceMalloc=alloc;adaptor.deviceFree=release;
 adaptor.setDevice=setDevice;
 adaptor.hostGetDevicePointer=alias;
 flagcxComm comm{};flagcxHeteroComm hetero{};flagcxProxyState proxy{};
 comm.heteroComm=&hetero;hetero.proxyState=&proxy;
 auto&state=proxy.uniRunnerState;flagcxStream_t caller{};createStream(&caller);
 char a[64],b[64];uniRunnerDagCacheKey key{};key.count=16;
 uniRunnerDagRuntimeBindings binding{};binding.inputBase=a;binding.inputBytes=64;
 uint64_t before[5],after[5];bool ready=false;int lanes=0;void*scratch=nullptr;
 for(int i=0;i<20;++i){
  assert(initUniRunner(&comm,caller,true)==flagcxSuccess);
  state.prepared->laneStreams=true;
  assert(reserveUniRunnerScratch(&state,64,&scratch)==flagcxSuccess);
  bool hit=false;assert(tryLoadCachedUniRunnerDag(&state,key,binding,&hit)==flagcxSuccess && hit);
  assert(prepareUniRunnerDagStreams(&state)==flagcxSuccess);
  assert(getDagNodeExecutionStream(&state,&state.dagNodes[0])==state.prepared->streams[1]);
  assert(getDagNodeExecutionStream(&state,&state.dagNodes[1])==state.prepared->streams[2]);
  assert(state.prepared->streams[1]!=state.prepared->streams[2]);
  assert(beginPreparedUniRunner(&state)==flagcxSuccess);
  assert(records.back().second==caller); // inputReady is recorded on caller.
  const auto input=state.prepared->inputReady;
  assert(waits.back().second==input);
  assert(joinPreparedUniRunner(&state)==flagcxSuccess);
  assert(waits.back().first==caller && waits.back().second==state.prepared->done[2]);
  assert(finishUniRunnerInvocation(&comm,flagcxSuccess)==flagcxSuccess);
  if(i==0)assert(flagcxUniRunnerResourceSnapshot(&comm,before,&ready,&lanes)==flagcxSuccess);
 }
 assert(materializations==1 && allocations==1);
 auto oldCompiled=std::weak_ptr<const uniRunnerCompiledDagTemplate>(compiled);
 compiled=std::make_shared<uniRunnerCompiledDagTemplate>();
 assert(!oldCompiled.expired()); // Prepared plan retains its borrowed compiler storage.
 assert(flagcxUniRunnerResourceSnapshot(&comm,after,&ready,&lanes)==flagcxSuccess && ready && lanes==2);
 for(int i=0;i<5;++i)assert(before[i]==after[i]);
 // A nested invocation cannot reset buffers currently owned by a live call.
 assert(initUniRunner(&comm,caller,true)==flagcxSuccess);
 assert(initUniRunner(&comm,caller,true)==flagcxInvalidUsage);
 assert(finishUniRunnerInvocation(&comm,flagcxSuccess)==flagcxSuccess);
 // Changing bindings must not replay stale user addresses (A -> B -> A).
 for(auto input:{b,a}){
  assert(initUniRunner(&comm,caller,true)==flagcxSuccess);binding.inputBase=input;bool hit=false;
  assert(tryLoadCachedUniRunnerDag(&state,key,binding,&hit)==flagcxSuccess);
  assert(state.dagNodes[0].nodeData.p2p.ops[0].addr==input);
  assert(finishUniRunnerInvocation(&comm,flagcxSuccess)==flagcxSuccess);
 }
 assert(materializations==3 && allocations==1);
 assert(oldCompiled.expired());
 // Persistent RED FIFO allocation survives repeated calls, while control and
 // trigger bytes are reset before repopulation; query occupancy only once.
 state.dagPlan.numRedNodes=2;state.dagPlan.numRedTasks=2;
 uniRunnerStaticExecutorSchedule schedule;size_t triggers=0,blocks=0;
 uint64_t* fifo=nullptr;
 for(int i=0;i<20;++i){
  assert(prepareStaticRedExecution(&hetero,&schedule,&triggers,&blocks)==flagcxSuccess);
  if(i==0)fifo=state.fifo->buffer;
  assert(state.fifo->buffer==fifo && hetero.uniRunnerFifoBuffer==fifo && triggers==2);
  for(size_t j=1;j<flagcxFifoIdxData;++j)assert(fifo[j]==0);
  for(size_t j=1;j<flagcxFifoIdxData;++j)fifo[j]=123; // Previous executor's completed state.
 }
 assert(fifoAllocations==1 && occupancyQueries==1 && state.resourceBuilds[4]==1);
 fifo[flagcxFifoIdxCapacity]=3;
 assert(prepareStaticRedExecution(&hetero,&schedule,&triggers,&blocks)==flagcxInvalidUsage);
 fifo[flagcxFifoIdxCapacity]=2;failAlias=true;
 assert(prepareStaticRedExecution(&hetero,&schedule,&triggers,&blocks)==flagcxSystemError);
 assert(state.fifo->buffer==nullptr && hetero.uniRunnerFifoBuffer==nullptr);
 failAlias=false;
 assert(prepareStaticRedExecution(&hetero,&schedule,&triggers,&blocks)==flagcxSuccess);
 assert(fifoAllocations==2 && occupancyQueries==1);
 // Shape/runtime changes rebuild, while reusable scratch capacity is explicit.
 assert(initUniRunner(&comm,caller,true)==flagcxSuccess);key.count=32;bool hit=false;
 assert(tryLoadCachedUniRunnerDag(&state,key,binding,&hit)==flagcxSuccess);
 assert(materializations==4);
 assert(reserveUniRunnerScratch(&state,128,&scratch)==flagcxSuccess && allocations==2);
 assert(finishUniRunnerInvocation(&comm,flagcxSuccess)==flagcxSuccess);
 // Failed drain retains every object instead of freeing data still in use.
 auto kept=state.prepared;auto streamCount=streams.size(),eventCount=events.size();
 failSync=state.prepared->streams[1];
 assert(cleanupUniRunner(&comm)==flagcxSystemError);
 assert(state.prepared==kept && streams.size()==streamCount && events.size()==eventCount && !memory.empty());
 syncFailure=flagcxInProgress;
 assert(cleanupUniRunner(&comm)==flagcxInProgress);
 assert(state.prepared==kept && streams.size()==streamCount && events.size()==eventCount);
 failSync=nullptr;
 assert(cleanupUniRunner(&comm)==flagcxSuccess && state.prepared==nullptr);
 assert(events.empty() && memory.empty() && streams.size()==1);
 destroyStream(caller);assert(streams.empty());
}
'''


def function(source, start):
    index = source.index(start)
    return source[index:source.index('\n}', index)+2]


class PreparedRuntimeTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which('c++'), 'C++ compiler required')
    def test_actual_runtime_reuses_resources_rebinds_and_preserves_failed_drain(self):
        source=(ROOT/'flagcx/runner/uni_runner_impl.cc').read_text()
        pieces=[function(source, start) for start in (
            'static flagcxResult_t cleanupDagScheduler(flagcxUniRunnerState *runnerState) {',
            'static inline flagcxStream_t\ngetDagNodeExecutionStream(',
            'static flagcxResult_t tryLoadCachedUniRunnerDag(',
            'static flagcxResult_t\nprepareUniRunnerDagStreams(',
            'flagcxResult_t initUniRunner(flagcxComm_t comm,',
            'flagcxResult_t reserveUniRunnerScratch(',
            'flagcxResult_t finishUniRunnerInvocation(',
            'flagcxResult_t flagcxUniRunnerResourceSnapshot(',
            'flagcxResult_t cleanupUniRunner(flagcxComm_t comm) {',
            'static flagcxResult_t beginPreparedUniRunner(',
            'static flagcxResult_t joinPreparedUniRunner(')]
        start = source.index('static flagcxResult_t\nprepareStaticRedExecution(')
        end = source.index('\nstatic void preserveFirstUniRunnerError', start)
        pieces.append('#define COMPILE_KERNEL_HOST\n#define USE_MUSA_ADAPTOR\n' + source[start:end])
        includes=sorted({str(p.parent) for p in (ROOT/'flagcx').rglob('*.h')})
        json_include=Path(os.environ.get('FLAGCX_TEST_JSON_INCLUDE',ROOT/'third-party/json/single_include'))
        if not (json_include/'nlohmann/json.hpp').is_file():
            self.skipTest('nlohmann include directory required')
        includes.append(str(json_include))
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp);cpp=tmp/'prepared.cc';exe=tmp/'prepared'
            cpp.write_text(HARNESS+'\n'.join(pieces)+MAIN)
            result=subprocess.run(['c++','-std=c++17',*[x for p in includes for x in ('-I',p)],str(cpp),'-o',str(exe)],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            result=subprocess.run([str(exe)],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)


if __name__=='__main__':unittest.main()
