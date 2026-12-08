"""Exercise real prepared-P2pAG control flow on two bounded bootstrap endpoints."""
from pathlib import Path
import os
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


def function(source, name):
    pattern = ''.join(re.escape(c) + r'\s*' for c in name if not c.isspace())
    match = re.search(pattern, source)
    if match is None:
        raise AssertionError('Production function missing: ' + name)
    start = match.start()
    return source[start:source.index('\n}', start) + 2]


HARNESS = r'''
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <sched.h>
#include "uni_runner_owner.h"
enum flagcxResult_t {flagcxSuccess,flagcxSystemError,flagcxInvalidUsage,
 flagcxInvalidArgument,flagcxInternalError,flagcxInProgress,flagcxNotSupported};
enum flagcxDataType_t {flagcxFloat32};
enum {flagcxEventDisableTiming,flagcxCommOpAllGather};
enum UniRunnerAlgorithm {uniRunnerAlgorithmGroupedAG=7,uniRunnerAlgorithmP2pAG=8};
#define INFO(...) do{}while(0)
#define FLAGCXCHECKGOTO(x,r,label) do{r=(x);if(r!=flagcxSuccess)goto label;}while(0)
using flagcxStream_t=void*;
#define FLAGCXCHECK(x) do{auto r=(x);if(r!=flagcxSuccess)return r;}while(0)
constexpr int MAXCHANNELS=4;
struct flagcxPreparedGroup {bool valid=true;};
struct uniRunnerPreparedP2p {
 flagcxPreparedGroup*group=nullptr;std::atomic<bool>active{false};
 const void*input=nullptr;void*output=nullptr;size_t count=0;
 uint64_t registrationEpoch=0;flagcxDataType_t datatype=flagcxFloat32;
 static void*operator new(size_t,const std::nothrow_t&)noexcept;
 static void operator delete(void*p)noexcept{free(p);}
 ~uniRunnerPreparedP2p();
};
struct uniRunnerPreparedRuntime {
 std::atomic<bool>active{false};std::array<int,2>commands{3,5};void*stream=(void*)123;
};
struct flagcxUniRunnerState{uint32_t hostOwner=0;uniRunnerPreparedRuntime*prepared=nullptr;
 uniRunnerPreparedP2p*preparedP2p=nullptr;void*groupedAgInputReadyEvent=nullptr;
 uint64_t resourceBuilds[5]{};void*cpyStream=nullptr;};
struct Proxy{bool initialized=false;flagcxResult_t asyncResult=flagcxSuccess;flagcxUniRunnerState uniRunnerState;};
struct Connector{int connected=0,registered=0;};struct Peer{Connector send[1],recv[1];};
struct Hetero{Proxy*proxyState;struct {Peer**peers=nullptr;}channels[MAXCHANNELS];
 void*uniRunnerTopology=nullptr;unsigned long connectSend[2]{},connectRecv[2]{};};using flagcxHeteroComm_t=Hetero*;
struct World;
struct Backend{World*world;int rank;};
struct Comm{int rank=0,nranks=2;Backend*bootstrap;Hetero*heteroComm;
 bool uniRunnerKernelSupported=true,streamValueSupported=true;
 struct {bool enabled=false;int runner=0,algorithm=0,operation=0;}perfEvidence;};using flagcxComm_t=Comm*;
struct Stats{int stateNew=0,stateDelete=0,init=0,setup=0,build=0,replay=0,ops=0;
 int reserve=0,destroy=0,sync=0,cleanup=0,dagInit=0,dagRun=0;bool failNew=false,failReserve=false,failBuild=false,failInit=false,failSetup=false;
 bool failCleanup=false,failDestroy=false;};
thread_local Stats*stats=nullptr;
void*uniRunnerPreparedP2p::operator new(size_t bytes,const std::nothrow_t&)noexcept{
 ++stats->stateNew;if(stats->failNew){stats->failNew=false;return nullptr;}return calloc(1,bytes);}
uniRunnerPreparedP2p::~uniRunnerPreparedP2p(){++stats->stateDelete;}
struct Box{bool full=false;size_t bytes=0;std::array<char,16>data{};};
struct World{
 std::mutex mutex;std::condition_variable cv;Box boxes[2][2][5]{};
 int sends[2][5]{};bool timeout=false;
 int tag(int t){switch(t){case 0x5a70:return 0;case 0x5a71:return 1;
  case 0x5960:return 2;case 0x5961:return 3;case 0x5a72:return 4;default:assert(false);return 0;}}
 flagcxResult_t send(int src,int dst,int t,void*data,size_t bytes){
  std::unique_lock<std::mutex>lock(mutex);auto&box=boxes[src][dst][tag(t)];
  if(!cv.wait_for(lock,std::chrono::seconds(2),[&]{return !box.full;})){timeout=true;return flagcxSystemError;}
  assert(bytes<=box.data.size());memcpy(box.data.data(),data,bytes);box.bytes=bytes;
  box.full=true;++sends[src][tag(t)];cv.notify_all();return flagcxSuccess;}
 flagcxResult_t recv(int src,int dst,int t,void*data,size_t bytes){
  std::unique_lock<std::mutex>lock(mutex);auto&box=boxes[src][dst][tag(t)];
  if(!cv.wait_for(lock,std::chrono::seconds(2),[&]{return box.full;})){timeout=true;return flagcxSystemError;}
  assert(box.bytes==bytes);memcpy(data,box.data.data(),bytes);box.full=false;
  cv.notify_all();return flagcxSuccess;}
};
flagcxResult_t bootstrapSend(Backend*b,int peer,int tag,void*p,int bytes){return b->world->send(b->rank,peer,tag,p,bytes);}
flagcxResult_t bootstrapRecv(Backend*b,int peer,int tag,void*p,int bytes){return b->world->recv(peer,b->rank,tag,p,bytes);}
std::atomic<uint64_t>flagcxRegistrationEpoch{1};
struct Pool{flagcxResult_t reserve(size_t){++stats->reserve;return stats->failReserve?flagcxSystemError:flagcxSuccess;}}streamValueBufferPool;
int flagcxCollProxyChannelForEdge(int src,int dst,int){return 1+(src*3+dst)%3;}
flagcxResult_t flagcxProxyInit(Hetero*h){++stats->init;if(stats->failInit)return flagcxSystemError;h->proxyState->initialized=true;return flagcxSuccess;}
flagcxResult_t flagcxProxyRecordAsyncError(Proxy*p,flagcxResult_t r){p->asyncResult=r;return r;}
flagcxResult_t flagcxTransportP2pSetup(Hetero*h,void*,int){++stats->setup;
 if(stats->failSetup)return flagcxSystemError;
 for(int peer=0;peer<2;++peer)for(int c=0;c<MAXCHANNELS;++c){
  if(h->connectSend[peer]&(1UL<<c))h->channels[c].peers[peer]->send[0].connected=1;
  if(h->connectRecv[peer]&(1UL<<c))h->channels[c].peers[peer]->recv[0].connected=1;
 }memset(h->connectSend,0,sizeof(h->connectSend));memset(h->connectRecv,0,sizeof(h->connectRecv));return flagcxSuccess;}
flagcxResult_t flagcxPreparedGroupDestroy(flagcxPreparedGroup**g){++stats->destroy;
 if(stats->failDestroy){stats->failDestroy=false;return flagcxInProgress;}delete*g;*g=nullptr;return flagcxSuccess;}
bool flagcxPreparedGroupValid(flagcxPreparedGroup*g){return g&&g->valid;}
flagcxResult_t flagcxPreparedGroupReplay(flagcxPreparedGroup*g,void*){assert(g&&g->valid);++stats->replay;return flagcxSuccess;}
flagcxResult_t flagcxPreparedGroupPoll(flagcxPreparedGroup*g){assert(g);return flagcxSuccess;}
flagcxResult_t cleanupUniRunnerOwned(Comm*c,const uniRunnerHostGuard&owner){
 assert(owner.owns(c->heteroComm->proxyState->uniRunnerState.hostOwner));++stats->cleanup;
 if(stats->failCleanup){stats->failCleanup=false;return flagcxInProgress;}
 assert(!c->heteroComm->proxyState->uniRunnerState.preparedP2p);
 c->heteroComm->proxyState->uniRunnerState.prepared=nullptr;return flagcxSuccess;}
struct Device{
 flagcxResult_t streamSynchronize(void*){++stats->sync;return flagcxSuccess;}
 flagcxResult_t eventCreate(void**e,int){*e=(void*)2;return flagcxSuccess;}
 flagcxResult_t eventRecord(void*,void*){return flagcxSuccess;}
 flagcxResult_t streamWaitEvent(void*,void*){return flagcxSuccess;}
}device;
Device*deviceAdaptor=&device;
thread_local int depth=0;
flagcxResult_t flagcxHeteroGroupStart(){assert(depth==0);++depth;return flagcxSuccess;}
flagcxResult_t flagcxHeteroSendOnChannel(const void*,size_t,flagcxDataType_t,int peer,Hetero*h,void*,int channel){
 assert(depth==1&&h->channels[channel].peers[peer]->send[0].connected);++stats->ops;return flagcxSuccess;}
flagcxResult_t flagcxHeteroRecvOnChannel(void*,size_t,flagcxDataType_t,int peer,Hetero*h,void*,int channel){
 assert(depth==1&&h->channels[channel].peers[peer]->recv[0].connected);++stats->ops;return flagcxSuccess;}
flagcxResult_t flagcxGroupEndPrepare(flagcxPreparedGroup**g){assert(depth==1&&!*g);--depth;++stats->build;
 if(stats->failBuild){stats->failBuild=false;return flagcxSystemError;}*g=new flagcxPreparedGroup{};return flagcxSuccess;}
'''

GROUPED_STUBS = r'''
flagcxResult_t resolveUniRunnerAlgorithm(UniRunnerAlgorithm,UniRunnerAlgorithm,
 UniRunnerAlgorithm,UniRunnerAlgorithm*out){*out=uniRunnerAlgorithmGroupedAG;return flagcxSuccess;}
int flagcxGetGroupDepth(){return 0;}
flagcxResult_t checkedUniRunnerTypeBytes(size_t a,size_t b,flagcxDataType_t,size_t*out){*out=a*b*4;return flagcxSuccess;}
flagcxResult_t flagcxReadUniRunnerAlgorithm(int64_t*out){*out=7;return flagcxSuccess;}
flagcxResult_t validateUniRunnerLaunchConfig(int){return flagcxSuccess;}
int resolveUniRunnerGroupedAGGroupSize(Comm*){return 1;}
flagcxResult_t initUniRunner(Comm*c,void*,const uniRunnerHostGuard&owner,bool){
 assert(owner.owns(c->heteroComm->proxyState->uniRunnerState.hostOwner));++stats->dagInit;return flagcxSuccess;}
flagcxResult_t initUniRunnerStateGroupedAG(flagcxUniRunnerState*,const void*,void*,size_t,flagcxDataType_t,Comm*,int){return flagcxSuccess;}
flagcxResult_t runUniRunner(Comm*,bool){++stats->dagRun;return flagcxSuccess;}
flagcxResult_t finishUniRunnerInvocation(Comm*,flagcxResult_t r,const uniRunnerHostGuard&){return r;}
flagcxResult_t submitUniRunnerP2pAllGather(const void*,void*,size_t,flagcxDataType_t,Comm*,void*,size_t){assert(false);return flagcxInternalError;}
'''

MAIN = r'''
struct Node{
 Stats stat;Proxy proxy;Hetero hetero{};Peer peers[MAXCHANNELS][2]{};Peer*ptrs[MAXCHANNELS][2]{};
 Backend backend{};Comm comm{};int input[32]{},a[64]{},b[64]{};
 Node(){hetero.proxyState=&proxy;comm.heteroComm=&hetero;comm.bootstrap=&backend;
  for(int c=0;c<MAXCHANNELS;++c){hetero.channels[c].peers=ptrs[c];for(int p=0;p<2;++p)ptrs[c][p]=&peers[c][p];}}
 void cleanup(){stats=&stat;auto*p=proxy.uniRunnerState.preparedP2p;if(p){delete p->group;delete p;proxy.uniRunnerState.preparedP2p=nullptr;}stats=nullptr;}
};
struct Fixture{
 World world;Node nodes[2];flagcxResult_t result[2]{};
 Fixture(){for(int r=0;r<2;++r){nodes[r].comm.rank=r;nodes[r].backend={&world,r};}}
 void run(bool changed0=false,size_t count=16,bool grouped=false){
  uint32_t owners[2];for(int r=0;r<2;++r)owners[r]=__atomic_load_n(&nodes[r].proxy.uniRunnerState.hostOwner,__ATOMIC_ACQUIRE);
  std::thread threads[2];for(int r=0;r<2;++r)threads[r]=std::thread([&,r]{
   auto&n=nodes[r];stats=&n.stat;
   result[r]=grouped?uniRunnerAllGather(n.input,n.a,count,flagcxFloat32,&n.comm,(void*)1)
    :submitUniRunnerPreparedAllGather(n.input,r==0&&changed0?n.b:n.a,count,flagcxFloat32,&n.comm,(void*)1,count*4);
   assert(depth==0);stats=nullptr;});
  for(auto&t:threads)t.join();assert(!world.timeout);
  for(int r=0;r<2;++r)assert(__atomic_load_n(&nodes[r].proxy.uniRunnerState.hostOwner,__ATOMIC_ACQUIRE)==owners[r]);
 }
 void expect(flagcxResult_t r){assert(result[0]==r&&result[1]==r);}
 ~Fixture(){for(auto&n:nodes)n.cleanup();}
};
int main(){
 // A paused DAG host owns the state even if its GPU has no queued work.
 for(int busy=0;busy<2;++busy){Fixture f;uniRunnerPreparedRuntime dag;
  auto&state=f.nodes[busy].proxy.uniRunnerState;state.prepared=&dag;dag.active=true;
  {uniRunnerHostGuard host(state.hostOwner);assert(host);
   f.run();f.expect(flagcxInvalidUsage);
   assert(state.prepared==&dag && dag.active && dag.commands[0]==3 && dag.stream==(void*)123);
   assert(state.hostOwner==1);
   for(auto&n:f.nodes)assert(n.stat.cleanup==0 && n.stat.setup==0 && n.stat.build==0 && n.stat.replay==0);
   assert(f.nodes[busy].stat.stateNew==0); // A loser never inspects/allocates a prepared owner.
  }
  dag.active=false;assert(state.hostOwner==0);
  f.run();f.expect(flagcxSuccess);assert(state.prepared==nullptr);
  for(auto&n:f.nodes)assert(n.proxy.uniRunnerState.hostOwner==0);
 }
 // GroupedAG also converges a busy shared owner in its existing preflight.
 for(int busy=0;busy<2;++busy){Fixture f;
  {uniRunnerHostGuard p2p(f.nodes[busy].proxy.uniRunnerState.hostOwner);
   f.run(false,16,true);f.expect(flagcxInvalidUsage);
   for(auto&n:f.nodes)assert(n.stat.dagInit==0 && n.stat.dagRun==0 && n.stat.cleanup==0);
  }
  f.run(false,16,true);f.expect(flagcxSuccess);
  for(auto&n:f.nodes)assert(n.stat.dagInit==1 && n.stat.dagRun==1);
 }
 // Root and non-root OOM: no cold setup or group submission on either rank.
 for(int failed=0;failed<2;++failed){Fixture f;f.nodes[failed].stat.failNew=true;
  f.run();f.expect(flagcxSystemError);
  for(auto&n:f.nodes){assert(!n.proxy.uniRunnerState.preparedP2p);assert(n.stat.setup==0&&n.stat.init==0&&n.stat.ops==0&&n.stat.replay==0);}
  f.run();f.expect(flagcxSuccess);}
 // Both ranks take global cold phases when only one cache needs rebuilding.
 {Fixture f;f.run();f.expect(flagcxSuccess);
  for(int i=0;i<20;++i){f.run();f.expect(flagcxSuccess);}
  const int a0=f.world.sends[0][1],a1=f.world.sends[1][0];
  const int cold0=f.world.sends[0][3],cold1=f.world.sends[1][2];
  for(int i=0;i<100;++i){f.run();f.expect(flagcxSuccess);}
  assert(f.world.sends[0][1]-a0==100&&f.world.sends[1][0]-a1==100);
  assert(f.world.sends[0][3]==cold0&&f.world.sends[1][2]==cold1);
  assert(f.nodes[0].stat.build==1&&f.nodes[1].stat.build==1);
  f.run(true);f.expect(flagcxSuccess);assert(f.nodes[0].stat.build==2&&f.nodes[1].stat.build==1);
  f.run();f.expect(flagcxSuccess);assert(f.nodes[0].stat.build==3&&f.nodes[1].stat.build==1);
  f.nodes[0].proxy.uniRunnerState.preparedP2p->registrationEpoch=0;
  f.run();f.expect(flagcxSuccess);assert(f.nodes[0].stat.build==4&&f.nodes[1].stat.build==1);
  auto*p=f.nodes[1].proxy.uniRunnerState.preparedP2p;p->active=true;
  f.run();f.expect(flagcxInvalidUsage);assert(p->active.load());p->active=false;
  assert(!f.nodes[0].proxy.uniRunnerState.preparedP2p->active.load());
 }
 for(int failed=0;failed<2;++failed){
  Fixture f;f.nodes[failed].stat.failReserve=true;f.run();f.expect(flagcxSystemError);
  for(auto&n:f.nodes)assert(n.stat.init==0&&n.stat.setup==0&&n.stat.build==0&&n.stat.replay==0);
 }
 for(int failed=0;failed<2;++failed){
  Fixture f;f.nodes[failed].stat.failBuild=true;f.run();f.expect(flagcxSystemError);
  for(auto&n:f.nodes){assert(n.stat.setup==1&&n.stat.replay==0);assert(!n.proxy.uniRunnerState.preparedP2p);}
  f.run();f.expect(flagcxSuccess);
 }
 {Fixture f;f.run();f.expect(flagcxSuccess);
  f.nodes[0].stat.failDestroy=true;f.run(true);f.expect(flagcxInProgress);
  assert(!f.nodes[0].proxy.uniRunnerState.preparedP2p->active.load());
  f.run(true);f.expect(flagcxSuccess);}
 {Fixture f;uniRunnerPreparedRuntime old[2];
  for(int r=0;r<2;++r)f.nodes[r].proxy.uniRunnerState.prepared=&old[r];
  f.nodes[1].stat.failCleanup=true;f.run();f.expect(flagcxInProgress);
  for(auto&n:f.nodes)assert(n.stat.setup==0&&n.stat.replay==0&&!n.proxy.uniRunnerState.preparedP2p);
  f.run();f.expect(flagcxSuccess);}
 // Partial bootstrap/connection init is terminal on every rank, not retried
 // locally against peers that already completed their corresponding phase.
 for(bool initFailure:{true,false})for(int failed=0;failed<2;++failed){
  Fixture f;if(initFailure)f.nodes[failed].stat.failInit=true;else f.nodes[failed].stat.failSetup=true;
  f.run();f.expect(flagcxSystemError);
  int inits[2]={f.nodes[0].stat.init,f.nodes[1].stat.init};
  int setups[2]={f.nodes[0].stat.setup,f.nodes[1].stat.setup};
  for(auto&n:f.nodes)assert(n.stat.build==0&&n.stat.replay==0&&n.proxy.asyncResult==flagcxSystemError);
  f.run();f.expect(flagcxSystemError);
  for(int r=0;r<2;++r)assert(f.nodes[r].stat.init==inits[r]&&f.nodes[r].stat.setup==setups[r]);
 }
 // Reject asymmetric half-connections instead of waiting for a missing setup.
 {Fixture f;int c=flagcxCollProxyChannelForEdge(0,1,0);
  f.nodes[0].peers[c][1].send[0].connected=1;
  f.run();f.expect(flagcxInvalidUsage);for(auto&n:f.nodes)assert(n.stat.setup==0&&n.stat.replay==0);}
}
'''


class PreparedConsensusTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which('c++'), 'C++ compiler required')
    def test_real_two_rank_preparation_converges_failures_and_cold_decisions(self):
        runner = (ROOT/'flagcx/runner/uni_runner_impl.cc').read_text()
        adaptor = (ROOT/'flagcx/adaptor/flagcx_device.cc').read_text()
        pieces = [function(adaptor, 'flagcxResult_t flagcxConvergeBootstrapStatus(')]
        pieces += [function(runner, name) for name in (
            'static flagcxResult_t agreeUniRunnerPreparation(',
            'static flagcxResult_t prepareUniRunnerAllGatherConnections(',
            'flagcxResult_t submitUniRunnerPreparedAllGather(')]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); cpp = root/'consensus.cc'; exe = root/'consensus'
            public=(ROOT/'flagcx/runner/uni_runner.cc').read_text()
            cpp.write_text(HARNESS+'\n#include "runner_result.h"\n'+'\n'.join(pieces)+GROUPED_STUBS+function(public,'flagcxResult_t uniRunnerAllGather(')+MAIN)
            # runner_result.h only needs the result enum supplied above.
            (root/'flagcx.h').write_text('#pragma once\n')
            command = ['c++', '-std=c++17', '-pthread', '-I'+str(root),
                       '-I'+str(ROOT/'flagcx/runner/include'), str(cpp), '-o', str(exe)]
            if os.environ.get('FLAGCX_TEST_ASAN'):
                command[1:1] = ['-fsanitize=address', '-g']
            compiled = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            ran = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
            self.assertEqual(ran.returncode, 0, ran.stderr)


if __name__ == '__main__':
    unittest.main()
