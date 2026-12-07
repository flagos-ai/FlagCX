"""Compile the actual preparation/executor code with allocation-order checks."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]

STUBS = r'''
#include <cassert>
#include <cstdlib>
#include <vector>
#include <string>
#include <set>
#define COMPILE_KERNEL_HOST
#define USE_PPU_ADAPTOR
enum flagcxResult_t {flagcxSuccess,flagcxInternalError,flagcxSystemError,flagcxNotSupported,flagcxUnhandledDeviceError,
                    flagcxInvalidArgument,flagcxInvalidUsage};
#define FLAGCXCHECK(x) do{auto r=(x);if(r!=flagcxSuccess)return r;}while(0)
#define TRACE(...) do{}while(0)
#define WARN(...) do{++warnings;}while(0)
int warnings=0;
bool debugOn=false;
#include "setup_trace.h"
constexpr int uniRunnerDagNodeTypeP2p=1,uniRunnerDagNodeTypeRed=2;
constexpr int uniRunnerDagCommIpc=0,uniRunnerDagCommNet=1;
constexpr int flagcxDevicePrimSend=1,TRANSPORT_NET=2,flagcxEventDisableTiming=0;
struct Op {int type,peerRank;size_t count;int datatype;void*addr;int channelId=0;};
struct Node {int nodeType;struct {struct {int numOps;Op*ops;}p2p;}nodeData;
 int numParents=0;int*parents=nullptr;int commDomain=0;};
struct Connector {int connected=0,registered=0;struct {int transport=TRANSPORT_NET,sameProcess=1;}proxyConn;};
using flagcxConnector=Connector;
struct Peer {Connector send[1],recv[1];};
struct Fifo {void*buffer=nullptr;flagcxResult_t flagcxRedFifoDestroy(){return flagcxSuccess;}};
struct flagcxUniRunnerState {int numDagNodes=0;Node*dagNodes=nullptr;void*netCommStream=nullptr;
 void**dagCompletionEvents=nullptr;size_t numDagCompletionEvents=0;Fifo*fifo=nullptr;
 size_t uniRunnerNThreads=512;int avgDivisor=0;void*redStream=nullptr;};
struct Proxy {bool initialized=false;flagcxUniRunnerState uniRunnerState;};
struct Hcomm {int rank=0;Proxy*proxyState;struct {Peer*peers[2];}channels[2];
 unsigned long connectSend[2]={},connectRecv[2]={};void*uniRunnerFifoBuffer=nullptr;};
using flagcxHeteroComm_t=Hcomm*;
struct Comm{};using flagcxComm_t=Comm*;
struct uniRunnerStaticExecutorSchedule {int numRedBlocks=1,numNetRedTasks=1,numNetRedBlocks=1;};
bool red=false,failInit=false,failSetup=false,incomplete=false,failRegistration=false;
bool failStream=false,failEvent=false;
int streams=0,events=0;
int initCalls=0,setupCalls=0,registrations=0,launches=0,reserves=0,convergences=0,remoteFailureAt=0;
std::vector<std::string> order;std::set<void*> registeredBuffers;
void allocation(const char*name){assert(!red);order.push_back(name);}
flagcxResult_t flagcxProxyInit(Hcomm*c){allocation("proxy");++initCalls;
 if(failInit)return flagcxSystemError;c->proxyState->initialized=true;return flagcxSuccess;}
flagcxResult_t flagcxStreamValueSupported(bool*b){*b=true;return flagcxSuccess;}
struct Pool{flagcxResult_t reserve(size_t){allocation("reserve");++reserves;return flagcxSuccess;}}streamValueBufferPool;
flagcxResult_t flagcxConvergeBootstrapStatus(Comm*,flagcxResult_t local,flagcxResult_t*common){
 ++convergences;*common=convergences==remoteFailureAt?flagcxSystemError:local;return flagcxSuccess;}
int flagcxCollProxyChannelForEdge(int src,int dst,int){return src==dst?0:1;}
flagcxResult_t flagcxTransportP2pSetup(Hcomm*c,void*,int){allocation("connect");++setupCalls;
 if(failSetup)return flagcxSystemError;
 for(int peer=0;peer<2;++peer)for(int channel=0;channel<2;++channel){
  if(c->connectSend[peer]&(1UL<<channel))c->channels[channel].peers[peer]->send[0].connected=!incomplete;
  if(c->connectRecv[peer]&(1UL<<channel))c->channels[channel].peers[peer]->recv[0].connected=!incomplete;
 }return flagcxSuccess;}
flagcxResult_t checkedUniRunnerTypeBytes(size_t n,size_t,int,size_t*bytes){*bytes=n*4;return flagcxSuccess;}
flagcxResult_t flagcxNetRegisterBuffer(Hcomm*,const void*addr,size_t,Connector**,int,int*registered,void**handle){
 allocation("register");if(failRegistration)return flagcxSystemError;
 if(registeredBuffers.insert(const_cast<void*>(addr)).second)++registrations;
 *registered=1;*handle=(void*)1;return flagcxSuccess;}
template<class T> flagcxResult_t flagcxCalloc(T**p,size_t n){allocation("calloc");*p=(T*)calloc(n,sizeof(T));return flagcxSuccess;}
struct Adaptor{
 flagcxResult_t streamCreate(void**p){allocation("net-stream");++streams;
  if(failStream)return flagcxSystemError;*p=(void*)1;return flagcxSuccess;}
 flagcxResult_t eventCreate(void**p,int){allocation("event");++events;
  if(failEvent)return flagcxSystemError;*p=(void*)1;return flagcxSuccess;}
}adaptor;
Adaptor*deviceAdaptor=&adaptor;
flagcxResult_t prepareStaticRedExecution(Hcomm*,uniRunnerStaticExecutorSchedule*,size_t*triggers,size_t*blocks){
 allocation("executor");*triggers=1;*blocks=1;return flagcxSuccess;}
template<class... A>flagcxResult_t flagcxLaunchStaticReduceKernel(A...){assert(!red);red=true;++launches;order.push_back("launch");return flagcxSuccess;}
flagcxResult_t submitStaticHostDag(flagcxUniRunnerState*,Hcomm*c){assert(red);order.push_back("submit");
 for(int peer=0;peer<2;++peer)for(int channel=0;channel<2;++channel){
  if(c->connectSend[peer]&(1UL<<channel))assert(c->channels[channel].peers[peer]->send[0].connected);
  if(c->connectRecv[peer]&(1UL<<channel))assert(c->channels[channel].peers[peer]->recv[0].connected);
 }return flagcxSuccess;}
template<class... A>flagcxResult_t abortAndDrainStaticExecution(A...){red=false;return flagcxSystemError;}
template<class... A>flagcxResult_t drainUniRunnerStreams(A...){red=false;return flagcxSuccess;}
template<class... A>flagcxResult_t waitForStaticStreamCompletion(A...){red=false;return flagcxSuccess;}
flagcxResult_t runDynamicDagFallback(Hcomm*,Comm* =nullptr){return flagcxNotSupported;}
'''

MAIN = r'''
int main(){
 debugOn=std::getenv("INFO")!=nullptr;
 Proxy proxy;Peer peer0,peer1;Hcomm comm;comm.proxyState=&proxy;
 for(auto&channel:comm.channels){channel.peers[0]=&peer0;channel.peers[1]=&peer1;}
 int buffer;Op ops[]={{flagcxDevicePrimSend,1,16,0,&buffer},{flagcxDevicePrimSend,1,16,0,&buffer},{0,1,16,0,&buffer}};
 Node nodes[2]={};nodes[0].nodeType=uniRunnerDagNodeTypeP2p;nodes[0].nodeData.p2p={3,ops};
 nodes[1].nodeType=uniRunnerDagNodeTypeRed;
 auto&state=proxy.uniRunnerState;state.dagNodes=nodes;state.numDagNodes=2;
 Comm consensus;
 assert(runStaticHostRed(&comm,&consensus)==flagcxSuccess);
 assert(setupCalls==1 && initCalls==1 && registrations==1 && launches==1);
 assert(order[order.size()-2]=="launch" && order.back()=="submit");
 // Reuse connected edges and registered buffers; no second transport setup.
 assert(runStaticHostRed(&comm,&consensus)==flagcxSuccess);
 assert(setupCalls==1 && initCalls==1 && registrations==1 && launches==2);
 for(int scenario=0;scenario<5;++scenario){
  peer1=Peer{};proxy.initialized=false;failInit=scenario==0;failSetup=scenario==1;
  incomplete=scenario==2;failRegistration=scenario==3;
  convergences=0;remoteFailureAt=scenario==4?2:0;
  int before=launches;assert(runStaticHostRed(&comm,&consensus)!=flagcxSuccess);
  assert(launches==before && !red);
 }
 failInit=failSetup=incomplete=failRegistration=false;remoteFailureAt=0;
 // A RED-only graph creates no communication resources or proxy threads.
 state.dagNodes=&nodes[1];state.numDagNodes=1;proxy.initialized=false;
 int before=initCalls,beforeSetup=setupCalls,beforeReserve=reserves;
 assert(runStaticHostRed(&comm)==flagcxSuccess);
 assert(initCalls==before && setupCalls==beforeSetup && reserves==beforeReserve);
 // IPC -> NET -> IPC dependencies need both cross-domain completion events.
 Node mixed[3]={};int parent0=0,parent1=1;
 for(auto&node:mixed){node.nodeType=uniRunnerDagNodeTypeP2p;node.nodeData.p2p={1,ops};}
 mixed[1].commDomain=uniRunnerDagCommNet;mixed[1].numParents=1;mixed[1].parents=&parent0;
 mixed[2].numParents=1;mixed[2].parents=&parent1;
 state.dagNodes=mixed;state.numDagNodes=3;state.netCommStream=nullptr;
 before=launches;beforeSetup=setupCalls;beforeReserve=reserves;
 int beforeInit=initCalls,beforeRegistrations=registrations,beforeEvents=events;
 convergences=0;
 assert(runStaticHostRed(&comm,&consensus)==flagcxInvalidUsage);
 assert(warnings==1 && launches==before && convergences>0 && !red);
 assert(initCalls==beforeInit && setupCalls==beforeSetup && reserves==beforeReserve);
 assert(registrations==beforeRegistrations && events==beforeEvents);
 // A stream creation error propagates without accepting GPU work.
 failStream=true;
 assert(prepareUniRunnerDagStreams(&state)==flagcxSystemError);
 assert(state.netCommStream==nullptr && launches==before && !red);
 failStream=false;
 assert(prepareUniRunnerDagStreams(&state)==flagcxSuccess && state.netCommStream!=nullptr);
 int beforeStreams=streams;
 assert(prepareUniRunnerDagStreams(&state)==flagcxSuccess && streams==beforeStreams);
 order.clear();peer1=Peer{};
 assert(runStaticHostRed(&comm,&consensus)==flagcxSuccess);
 assert(launches==before+1 && events==beforeEvents+2 && !red);
 assert(state.numDagCompletionEvents==3 && state.dagCompletionEvents[0]!=nullptr);
 assert(state.dagCompletionEvents[1]!=nullptr && state.dagCompletionEvents[2]==nullptr);
 assert(order[order.size()-2]=="launch" && order.back()=="submit");
 free(state.dagCompletionEvents);state.dagCompletionEvents=nullptr;state.numDagCompletionEvents=0;
 // Completion event failure must also stop before launching RED.
 before=launches;failEvent=true;
 assert(runStaticHostRed(&comm,&consensus)==flagcxSystemError);
 assert(launches==before && !red);
 free(state.dagCompletionEvents);state.dagCompletionEvents=nullptr;state.numDagCompletionEvents=0;
 failEvent=false;
 // The trace helper must preserve errors and skip logging in normal runs.
 assert(flagcxSetupCall(0,1,2,"recv","failure",[]{return flagcxSystemError;})==flagcxSystemError);
 bool started=false;void*connection=nullptr;
 for(int i=0;i<3;++i)assert(flagcxSetupPollCall(0,1,2,"recv","accept",&started,&connection,[&]{
  if(i==2)connection=(void*)1;return flagcxSuccess;})==flagcxSuccess);
}
'''


class ConnectionPreparationTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which('c++'), 'C++ compiler required')
    def test_real_preparation_completes_before_red_and_failures_prevent_launch(self):
        source=(ROOT/'flagcx/runner/uni_runner_impl.cc').read_text()
        start=source.index('static flagcxResult_t\nprepareUniRunnerP2pConnections(')
        end=source.index('static flagcxResult_t recoverFailedStaticCollectiveLaunch',start)
        helper_start=source.index('static flagcxResult_t\nprepareUniRunnerDagStreams(')
        streams=source[helper_start:source.index('\n}',helper_start)+2]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'debug.h').write_text('#pragma once\n#include <cstdio>\nconstexpr int FLAGCX_NET=1,FLAGCX_P2P=2;\n#define INFO(flags,...) do{if(debugOn){std::printf(__VA_ARGS__);std::puts("");}}while(0)\n')
            (root/'runner.cpp').write_text(STUBS+streams+source[start:end]+MAIN)
            compiled=subprocess.run(['c++','-std=c++17','-I',str(root),'-I',str(ROOT/'flagcx/core/include'),
                                      str(root/'runner.cpp'),'-o',str(root/'runner')],capture_output=True,text=True)
            self.assertEqual(compiled.returncode,0,compiled.stderr)
            for info in (False,True):
                env=dict(os.environ)
                env.pop('INFO',None)
                if info:env['INFO']='1'
                result=subprocess.run([str(root/'runner')],env=env,capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stderr)
                if info:
                    self.assertIn('operation=connections begin',result.stdout)
                    self.assertIn('operation=failure end result=2',result.stdout)
                    self.assertEqual(result.stdout.count('operation=accept begin'),1)
                    self.assertEqual(result.stdout.count('operation=accept end result=0'),1)
                else:self.assertEqual(result.stdout,'')


if __name__=='__main__':unittest.main()
