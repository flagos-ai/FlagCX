"""Run production group compilation/replay and proxy retirement on a CPU adaptor."""
from pathlib import Path
import os
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


def function(source, name):
    pattern = "".join(re.escape(c) + r"\s*" for c in name if not c.isspace())
    match = re.search(pattern, source)
    if match is None:
        raise AssertionError("Production function missing: " + name)
    start = match.start()
    return source[start:source.index('\n}', start) + 2]


HARNESS = r'''
#ifdef __APPLE__
typedef struct { unsigned long bits[16]; } cpu_set_t;
#endif
#include "adaptor.h"
#include "group.h"
#include "flagcx_hetero.h"
#include "uni_runner_prepared.h"
#include "runner_result.h"
#include "global_comm.h"
#include "launch_kernel.h"
#include "proxy.h"
#include "p2p.h"
#include "net.h"
#include "transport.h"
#include <cassert>
#include <cstdlib>
#include <set>
#include <new>
std::atomic<uint64_t> cpuAllocations{0};
long failAllocation=-1;
void* operator new(size_t n){
 if(failAllocation==0){failAllocation=-1;throw std::bad_alloc();}
 if(failAllocation>0)--failAllocation;
 cpuAllocations.fetch_add(1);void*p=malloc(n?n:1);if(!p)throw std::bad_alloc();return p;
}
void operator delete(void*p)noexcept{free(p);}
void operator delete(void*p,size_t)noexcept{free(p);}
enum {proxyRecv=0,proxySend=1};
FLAGCX_TEMPLETELIST_DEFINE(ProdProgChannel, struct flagcxProxyOps, prodPrevChannel, prodNextChannel);
int flagcxDebugLevel=0;
uint64_t flagcxDebugMask=0;
thread_local int flagcxDebugNoWarn=0;
void flagcxDebugLog(flagcxDebugLogLevel,unsigned long,const char*,int,const char*,...) {}
void flagcxLoadParam(const char*,int64_t value,int64_t,int64_t*cache){*cache=value;}
flagcxDeviceAdaptor fake{};
flagcxDeviceAdaptor*deviceAdaptor=&fake;
void(*onSync)()=nullptr;
int failDestroyAfter=-1;
int created=0,destroyed=0,recorded=0,failRecord=0,registrations=0;
bool gpuReady=true,requestReady=true,failPrepare=false;
std::set<void*> events;
flagcxResult_t flagcxProxyInit(flagcxHeteroComm_t){return flagcxSuccess;}
flagcxResult_t flagcxTransportP2pSetup(flagcxHeteroComm_t,flagcxTopoGraph*,int,int*){return flagcxSuccess;}
flagcxResult_t flagcxNetCancelRelaySendOp(flagcxProxyOp*){return flagcxSuccess;}
flagcxResult_t flagcxProxyRecordAsyncError(flagcxProxyState*state,flagcxResult_t r){state->asyncResult=r;return r;}
int64_t flagcxP2pChunks=8,flagcxNetChunks=8,flagcxNetChunkSize=4096;
size_t computeP2pChunkSize(size_t){return 4096;}
bool failBufferRegistration=false;
flagcxResult_t flagcxP2pRegisterBuffer(flagcxHeteroComm_t,const void*,size_t,int*,int,
 int*reg,uintptr_t*,uintptr_t**remote,int*){
 ++registrations;if(failBufferRegistration)return flagcxSystemError;
 *reg=1;*remote=(uintptr_t*)0x1234;return flagcxSuccess;
}
flagcxResult_t flagcxNetRegisterBuffer(flagcxHeteroComm_t,const void*,size_t,
 flagcxConnector**,int,int*reg,void**handle){++registrations;
 if(failBufferRegistration)return flagcxSystemError;*reg=1;*handle=(void*)0x123;return flagcxSuccess;}
flagcxResult_t flagcxTransportPrepareProxyOp(flagcxHeteroComm_t comm,flagcxProxyOp*op,
 void*buffer,size_t bytes,int peer,flagcxDataType_t dtype){
 if(failPrepare)return flagcxSystemError;
 op->rank=comm->rank;op->dtype=dtype;
 return op->connection->transport==TRANSPORT_P2P
  ?flagcxP2pPrepareProxyOp(comm,op,buffer,bytes,peer,dtype)
  :flagcxNetPrepareProxyOp(comm,op,buffer,bytes,peer,dtype);
}
'''

MAIN = r'''
struct Fixture {
 std::unique_ptr<flagcxProxyState> state{new flagcxProxyState{}};
 flagcxHeteroComm comm{};
 flagcxTasks::Peer tasks[2]{};
 flagcxHeteroComm::P2pSchedulePair schedule[2]{};
 flagcxChannelPeer peers[MAXCHANNELS][2]{};
 flagcxChannelPeer* arrays[MAXCHANNELS][2]{};
 flagcxProxyConnection connections[MAXCHANNELS][2]{};
 sendNetResources send{};recvNetResources recv{};flagcxNetAdaptor net{};
 int buffer[128]{};
 Fixture(){
  comm.rank=0;comm.nRanks=comm.localRanks=2;comm.proxyState=state.get();
  comm.tasks.peers=tasks;comm.p2pSchedule=schedule;schedule[1]={1,1};
  comm.groupNext=comm.preconnectNext=reinterpret_cast<flagcxHeteroComm*>(0x1);
  pthread_mutex_init(&state->mutex,nullptr);pthread_cond_init(&state->cond,nullptr);
  net.test=[](void*,int*done,int*){*done=requestReady;return flagcxSuccess;};
  send.netAdaptor=recv.netAdaptor=&net;
  for(int c=0;c<MAXCHANNELS;++c){
   comm.channels[c].peers=arrays[c];
   for(int peer=0;peer<2;++peer){
    arrays[c][peer]=&peers[c][peer];
    for(int dir=0;dir<2;++dir){
     auto&connector=dir?peers[c][peer].send[0]:peers[c][peer].recv[0];
     connector.connected=1;connector.proxyConn.sameProcess=1;connector.proxyConn.connection=&connections[c][dir];
     connections[c][dir].send=dir;connections[c][dir].transport=c==2?TRANSPORT_NET:TRANSPORT_P2P;
     connections[c][dir].transportResources=dir?(void*)&send:(void*)&recv;
    }
   }
  }
 }
 void task(bool send,int channel,int peer=1,void*buff=nullptr){
  auto*t=(flagcxTaskP2p*)calloc(1,sizeof(flagcxTaskP2p));
  t->buff=buff?buff:buffer;t->bytes=64;t->dtype=flagcxFloat32;t->channelId=channel;
  t->stream=(flagcxStream_t)1;t->opId=INT_MAX;t->step=-1;
  if(send)flagcxIntruQueueEnqueue(&tasks[peer].sendQueue,t);
  else flagcxIntruQueueEnqueue(&tasks[peer].recvQueue,t);
  flagcxGroupCommJoin(&comm);
 }
 flagcxPreparedGroup* prepare(bool self=false){
  assert(flagcxHeteroGroupStart()==flagcxSuccess);
  if(self){task(true,0,0,buffer);task(false,0,0,buffer+32);}
  else for(int c:{1,2}){task(true,c);task(false,c);}
  flagcxPreparedGroup*group=nullptr;
  assert(flagcxGroupEndPrepare(&group)==flagcxSuccess);
  return group;
 }
 void retire(){
  for(int c=0;c<MAXCHANNELS;++c){
   auto&ops=state->proxyOps[c];
   while(!flagcxIntruQueueEmpty(&ops.prodPeers.recvQueue))
    flagcxProxyRetireOp(state.get(),&ops.prodPeers.recvQueue,flagcxIntruQueueHead(&ops.prodPeers.recvQueue));
   while(!flagcxIntruQueueEmpty(&ops.prodPeers.sendQueue))
    flagcxProxyRetireOp(state.get(),&ops.prodPeers.sendQueue,flagcxIntruQueueHead(&ops.prodPeers.sendQueue));
  }
  int idle=1;flagcxProxyDrainDeferredRelayOps(state.get(),&idle);
 }
 ~Fixture(){assert(state->pendingTransportOps==0);pthread_cond_destroy(&state->cond);pthread_mutex_destroy(&state->mutex);}
};
Fixture*activeFixture=nullptr;
void progressSync(){activeFixture->retire();}
flagcxResult_t enqueuePreparedTask(bool send,const void*buffer,size_t count,
 flagcxDataType_t dtype,int peer,flagcxHeteroComm_t comm,flagcxStream_t stream,int channel,int opId,int step){
 assert(flagcxHeteroGroupStart()==flagcxSuccess);
 auto*t=(flagcxTaskP2p*)calloc(1,sizeof(flagcxTaskP2p));
 t->buff=const_cast<void*>(buffer);t->bytes=count*4;t->dtype=dtype;t->channelId=channel;
 t->stream=stream;t->opId=opId;t->step=step;
 if(send)flagcxIntruQueueEnqueue(&comm->tasks.peers[peer].sendQueue,t);
 else flagcxIntruQueueEnqueue(&comm->tasks.peers[peer].recvQueue,t);
 flagcxGroupCommJoin(comm);return flagcxHeteroGroupEnd();
}
flagcxResult_t flagcxHeteroSendOnChannel(const void*b,size_t n,flagcxDataType_t d,int peer,
 flagcxHeteroComm_t comm,flagcxStream_t s,int c,int id,int step){return enqueuePreparedTask(true,b,n,d,peer,comm,s,c,id,step);}
flagcxResult_t flagcxHeteroRecvOnChannel(void*b,size_t n,flagcxDataType_t d,int peer,
 flagcxHeteroComm_t comm,flagcxStream_t s,int c,int id,int step){return enqueuePreparedTask(false,b,n,d,peer,comm,s,c,id,step);}
flagcxResult_t cleanupUniRunnerOwned(flagcxComm_t,const uniRunnerHostGuard&){assert(false);return flagcxInternalError;}
flagcxResult_t flagcxConvergeBootstrapStatus(flagcxComm_t,flagcxResult_t r,flagcxResult_t*c){*c=r;return flagcxSuccess;}
static flagcxResult_t agreeUniRunnerPreparation(flagcxComm_t,flagcxResult_t r,bool need,
 flagcxResult_t*c,bool*any){*c=r;*any=need;return flagcxSuccess;}
static flagcxResult_t prepareUniRunnerAllGatherConnections(flagcxComm_t){return flagcxSuccess;}

flagcxResult_t checkedUniRunnerTypeBytes(size_t n,size_t mult,flagcxDataType_t,size_t*b){*b=n*mult*4;return flagcxSuccess;}
static flagcxResult_t launchHostDagNode(flagcxUniRunnerState*,flagcxHeteroComm_t,uniRunnerDagNode*){
 assert(false);return flagcxInternalError; // Compiled replay must bypass this.
}
/* P2P_AND_COMMAND_IMPLEMENTATIONS */
int main(){
 fake.getDevice=[](int*d){*d=0;return flagcxSuccess;};fake.setDevice=[](int){return flagcxSuccess;};
 fake.deviceMalloc=[](void**p,size_t n,flagcxMemType_t,flagcxStream_t){*p=calloc(1,n);return flagcxSuccess;};
 fake.deviceFree=[](void*p,flagcxMemType_t,flagcxStream_t){free(p);return flagcxSuccess;};
 fake.hostGetDevicePointer=[](void**d,void*h){*d=h;return flagcxSuccess;};
 fake.streamCreate=[](flagcxStream_t*p){*p=(flagcxStream_t)malloc(1);return flagcxSuccess;};
 fake.streamDestroy=[](flagcxStream_t p){free(p);return flagcxSuccess;};
 fake.streamCopy=[](flagcxStream_t*p,void*){*p=(flagcxStream_t)malloc(1);return flagcxSuccess;};
 fake.streamFree=[](flagcxStream_t p){free(p);return flagcxSuccess;};
 fake.streamSynchronize=[](flagcxStream_t){if(onSync)onSync();return flagcxSuccess;};
 fake.streamWaitValue64=[](flagcxStream_t,void*,uint64_t,int){return flagcxSuccess;};
 fake.streamWriteValue64=[](flagcxStream_t,void*p,uint64_t v,int){*(uint64_t*)p=v;return flagcxSuccess;};
 fake.deviceMemcpy=[](void*d,void*s,size_t n,flagcxMemcpyType_t,flagcxStream_t,void*){memcpy(d,s,n);return flagcxSuccess;};
 fake.eventCreate=[](flagcxEvent_t*p,flagcxEventType_t){*p=(flagcxEvent_t)malloc(1);events.insert(*p);++created;return flagcxSuccess;};
 fake.eventDestroy=[](flagcxEvent_t p){
  if(failDestroyAfter==0){failDestroyAfter=-1;return flagcxInProgress;}
  if(failDestroyAfter>0)--failDestroyAfter;
  assert(events.erase(p)==1);free(p);++destroyed;return flagcxSuccess;};
 fake.eventRecord=[](flagcxEvent_t e,flagcxStream_t){assert(events.count(e));return ++recorded==failRecord?flagcxSystemError:flagcxSuccess;};
 fake.streamWaitEvent=[](flagcxStream_t,flagcxEvent_t){return flagcxSuccess;};
 fake.eventQuery=[](flagcxEvent_t){return gpuReady?flagcxSuccess:flagcxInProgress;};
 {
  Fixture f;auto*g=f.prepare();auto ops=g->operations;
  assert(ops.size()==4 && g->ready.size()==4 && created>=5);
  // Preparation did not record readiness or publish a single operation.
  assert(f.state->pendingTransportOps==0);
  for(auto*op:ops)assert(op->prepareMode==flagcxProxyPrepareMode::Resources);
  assert(f.connections[2][0].collGeneration==0 && f.connections[2][1].collGeneration==0);
  uint64_t before[flagcxGroupResourceCount],after[flagcxGroupResourceCount];
  flagcxReadGroupResources(before);const int allocs=created,regs=registrations;
  uint64_t hash=0,generation=0;const auto cpuBefore=cpuAllocations.load();
  for(int i=0;i<120;++i){ // 20 warmups + 100 stable measured replays.
   assert(flagcxPreparedGroupReplay(g,(flagcxStream_t)(uintptr_t)(i%2+1))==flagcxSuccess);
   assert(g->operations==ops && f.state->pendingTransportOps==4);
   assert(g->semaphore->signals[1]==0 && !g->semaphore->pollEnd());
   auto*ipc=ops[0];auto*net=ops[2];
   assert(ipc->args.p2pOpHash>hash);hash=ipc->args.p2pOpHash;
   assert(net->args.collTransport.generation>generation);generation=net->args.collTransport.generation;
   assert(net->args.collTransport.scoreboard.entries==net->args.collTransport.entries);
   assert(net->args.regHandle==(void*)0x123);
   f.retire();assert(flagcxPreparedGroupPoll(g)==flagcxSuccess);
   assert(f.state->pendingTransportOps==0);
  }
  flagcxReadGroupResources(after);
  for(int i=0;i<flagcxGroupResourceCount;++i)assert(before[i]==after[i]);
  assert(created==allocs && registrations==regs && cpuAllocations.load()==cpuBefore);
  // GPU completion and request retirement are independent requirements.
  assert(flagcxPreparedGroupReplay(g,(flagcxStream_t)1)==flagcxSuccess);gpuReady=false;
  f.retire();assert(flagcxPreparedGroupReplay(g,(flagcxStream_t)1)==flagcxInProgress);
  assert(flagcxPreparedGroupDestroy(&g)==flagcxInProgress && g);
  gpuReady=true;f.retire();assert(flagcxPreparedGroupPoll(g)==flagcxSuccess);
  assert(flagcxPreparedGroupReplay(g,(flagcxStream_t)1)==flagcxSuccess);
  auto*pending=ops[2];pending->args.subs[0].requests[0]=(void*)0x456;
  requestReady=false;f.retire();assert(flagcxPreparedGroupPoll(g)==flagcxInProgress);
  assert(flagcxPreparedGroupDestroy(&g)==flagcxInProgress && g);
  requestReady=true;f.retire();assert(flagcxPreparedGroupPoll(g)==flagcxSuccess);
  // Changed connector cannot silently use the cached connection/registration.
  f.peers[1][1].recv[0].connected=0;assert(!flagcxPreparedGroupValid(g));
  assert(flagcxPreparedGroupReplay(g,(flagcxStream_t)1)==flagcxInvalidUsage);
  f.peers[1][1].recv[0].connected=1;
  // A rejected GPU prefix is cancelled, drained, and permanently poisoned.
  failRecord=recorded+2;
  assert(flagcxPreparedGroupReplay(g,(flagcxStream_t)1)==flagcxSystemError);
  assert(flagcxPreparedGroupReplay(g,(flagcxStream_t)1)==flagcxSystemError);
  assert(flagcxPreparedGroupDestroy(&g)==flagcxSuccess && !g);
 }
 {
  Fixture f;auto*g=f.prepare(true);
  assert(flagcxPreparedGroupReplay(g,(flagcxStream_t)1)==flagcxSuccess);
  assert(g->operations.size()==1 && g->operations[0]->selfCopy);
  f.retire();assert(flagcxPreparedGroupDestroy(&g)==flagcxSuccess);
 }
 {
  Fixture f;auto*g=f.prepare(); // Never executed: unrecorded events can be freed.
  failDestroyAfter=1;
  assert(flagcxPreparedGroupDestroy(&g)==flagcxInProgress);
  assert(g && !flagcxPreparedGroupValid(g));
  assert(flagcxPreparedGroupReplay(g,(flagcxStream_t)1)==flagcxInvalidUsage);
  assert(flagcxPreparedGroupDestroy(&g)==flagcxSuccess);
 }
 {
  Fixture f;flagcxPreparedGroup*g=nullptr;failPrepare=true;
  assert(flagcxHeteroGroupStart()==flagcxSuccess);f.task(true,1);f.task(false,1);
  assert(flagcxGroupEndPrepare(&g)==flagcxSystemError);
  assert(flagcxGetGroupDepth()==0);assert(flagcxGroupDrainRejected(&f.comm)==flagcxSuccess);
  assert(flagcxPreparedGroupDestroy(&g)==flagcxSuccess);failPrepare=false;
 }
 {
  Fixture f;flagcxPreparedGroup*g=nullptr;
  assert(flagcxHeteroGroupStart()==flagcxSuccess);f.task(true,1);f.task(false,1);
  failAllocation=0;assert(flagcxGroupEndPrepare(&g)==flagcxSystemError);
  assert(flagcxGetGroupDepth()==0 && flagcxGroupCommHead==nullptr);
  assert(flagcxPreparedGroupDestroy(&g)==flagcxSuccess);
 }
 {
  Fixture f;const int frees=destroyed;
  assert(flagcxHeteroGroupStart()==flagcxSuccess);f.task(true,1);f.task(false,1);
  assert(flagcxGroupEndInternal(true)==flagcxSuccess);
  assert(f.state->pendingTransportOps==2);f.retire();
  assert(f.state->pendingTransportOps==0 && destroyed==frees+3);
 }
 {
  Fixture f;activeFixture=&f;onSync=progressSync;
  flagcxComm comm{};comm.nranks=2;comm.heteroComm=&f.comm;
  int outA[128]{},outB[128]{};
  const auto run=[&](void*out,size_t n=16){
   return submitUniRunnerPreparedAllGather(f.buffer,out,n,flagcxFloat32,&comm,(flagcxStream_t)1,n*4);
  };
  for(int i=0;i<20;++i)assert(run(outA)==flagcxSuccess);
  const auto builds=flagcxGroupResourceBuilds[flagcxResourceGroup].load();
  const auto cpu=cpuAllocations.load();const int eventCount=created;
  for(int i=0;i<100;++i)assert(run(outA)==flagcxSuccess);
  assert(flagcxGroupResourceBuilds[flagcxResourceGroup].load()==builds);
  assert(created==eventCount && cpuAllocations.load()==cpu);
  assert(run(outB)==flagcxSuccess && run(outA)==flagcxSuccess);
  assert(flagcxGroupResourceBuilds[flagcxResourceGroup].load()==builds+2);
  assert(run(outA,8)==flagcxSuccess);
  flagcxRegistrationEpoch.fetch_add(1);
  assert(run(outA,8)==flagcxSuccess);
  assert(flagcxGroupResourceBuilds[flagcxResourceGroup].load()==builds+4);
  assert(releaseUniRunnerPreparedGroups(&f.state->uniRunnerState)==flagcxSuccess);
  assert(f.state->uniRunnerState.preparedP2p==nullptr);
  onSync=nullptr;activeFixture=nullptr;
 }
 {
  Fixture f;auto&state=f.state->uniRunnerState;uniRunnerPreparedRuntime p;
  state.prepared=&p;p.active=false;
  state.cpyStream=(flagcxStream_t)2;state.ipcCommStream=(flagcxStream_t)1;
  state.netCommStream=(flagcxStream_t)4;state.redStream=(flagcxStream_t)5;
  uniRunnerDagNode nodes[4]{};uint64_t flags[4]{};void*addresses[4];
  for(int i=0;i<4;++i){nodes[i].nodeIdx=i;addresses[i]=&flags[i];}
  int output[128]{};f.buffer[0]=123;
  nodes[0].nodeType=uniRunnerDagNodeTypeCpy;
  nodes[0].nodeData.cpy={};nodes[0].nodeData.cpy.src=f.buffer;
  nodes[0].nodeData.cpy.dst=output;nodes[0].nodeData.cpy.count=16;nodes[0].nodeData.cpy.datatype=flagcxFloat32;
  uniRunnerP2pOpData ops[2]{};
  for(int i=0;i<2;++i){ops[i].type=i?flagcxDevicePrimRecv:flagcxDevicePrimSend;
   ops[i].addr=output;ops[i].count=16;ops[i].datatype=flagcxFloat32;ops[i].peerRank=1;ops[i].channelId=1;}
  int parents[]={0,3},parent1=1;
  nodes[1].nodeType=uniRunnerDagNodeTypeP2p;nodes[1].nodeData.p2p.numOps=2;nodes[1].nodeData.p2p.ops=ops;
  nodes[1].numParents=2;nodes[1].parents=parents;
  nodes[2].nodeType=uniRunnerDagNodeTypeP2p;nodes[2].commDomain=uniRunnerDagCommNet;
  nodes[2].numParents=1;nodes[2].parents=&parent1;
  nodes[3].nodeType=uniRunnerDagNodeTypeRed;
  state.dagNodes=nodes;state.numDagNodes=4;state.streamFlags=addresses;state.streamFlagsSize=4;
  int order[]={0,3,1,2};state.dagPlan.topoOrder=order;state.dagPlan.numNodes=4;
  flagcxEvent_t complete[4]{};
  assert(fake.eventCreate(&complete[0],flagcxEventDisableTiming)==flagcxSuccess);
  assert(fake.eventCreate(&complete[1],flagcxEventDisableTiming)==flagcxSuccess);
  state.dagCompletionEvents=complete;
  assert(prepareUniRunnerHostGroups(&f.comm)==flagcxSuccess && p.groupsReady);
  assert(p.groups[1] && !p.groups[2]); // Empty join is dependency-only.
  int waitEvents=0,waitValues=0,groups=0;
  for(const auto&cmd:p.commands){
   waitEvents+=cmd.type==uniRunnerHostCommandType::WaitEvent;
   waitValues+=cmd.type==uniRunnerHostCommandType::Wait;
   groups+=cmd.type==uniRunnerHostCommandType::Group;
  }
  assert(waitEvents==2 && waitValues==1 && groups==1);
  const auto allocations=cpuAllocations.load();
  for(int i=0;i<120;++i){
   state.ipcCommStream=(flagcxStream_t)(uintptr_t)(i%2?6:1); // Rebind caller wrapper.
   assert(prepareUniRunnerHostGroups(&f.comm)==flagcxSuccess);
   assert(submitStaticHostDag(&state,&f.comm)==flagcxSuccess);
   f.retire();
   assert(flags[0]==flagcxStreamFlagDone && flags[1]==flagcxStreamFlagDone && flags[2]==flagcxStreamFlagDone);
   assert(output[0]==123);
  }
  assert(cpuAllocations.load()==allocations);
  assert(releaseUniRunnerPreparedGroups(&state)==flagcxSuccess);
  fake.eventDestroy(complete[0]);fake.eventDestroy(complete[1]);state.prepared=nullptr;
 }
 {
  Fixture f;auto&state=f.state->uniRunnerState;uniRunnerPreparedRuntime p;
  state.prepared=&p;p.active=false;p.groupsReady=true;p.bound=true;
  auto*g0=f.prepare();auto*g1=f.prepare();auto*g2=f.prepare();p.groups={g0,g1,g2};
  p.commands.push_back({uniRunnerHostCommandType::Group,(flagcxStream_t)1,true});
  p.commands.back().group=g0;
  // The first group retires, but a live proxy descriptor pins the second.
  auto*pending=g1->operations.front();pending->preparedRetired=false;
  assert(retirePreparedUniRunnerGroups(&p,true)==flagcxInProgress);
  assert(p.groupsRetiring && !p.groups[0] && p.groups[1]==g1 && p.groups[2]==g2);
  assert(submitStaticHostDag(&state,&f.comm)==flagcxInvalidUsage);
  assert(prepareUniRunnerHostGroups(&f.comm)==flagcxInProgress);
  assert(p.commands.size()==1 && p.groups.size()==3);
  pending->preparedRetired=true;
  // A partially accepted destroy also retains ownership and cannot replay.
  failDestroyAfter=0;
  assert(prepareUniRunnerHostGroups(&f.comm)==flagcxInProgress);
  assert(p.groupsRetiring && p.groups[1]==g1 && !flagcxPreparedGroupValid(g1));
  assert(submitStaticHostDag(&state,&f.comm)==flagcxInvalidUsage);
  failDestroyAfter=0;
  assert(releaseUniRunnerPreparedGroups(&state)==flagcxInProgress);
  assert(p.groups[1]==g1 && p.groups[2]==g2);
  failDestroyAfter=-1;
  assert(prepareUniRunnerHostGroups(&f.comm)==flagcxSuccess);
  assert(!p.groupsRetiring && p.groupsReady && p.groups.empty() && p.commands.empty());
  assert(submitStaticHostDag(&state,&f.comm)==flagcxSuccess);
  assert(releaseUniRunnerPreparedGroups(&state)==flagcxSuccess);
  state.prepared=nullptr;
 }
 {
  Fixture f;flagcxProxyOp op{};flagcxNetRelaySendState*relay=nullptr;
  relay=(flagcxNetRelaySendState*)calloc(1,sizeof(*relay));
  op.prepared=true;op.connection=&f.connections[2][1];op.relaySendState=relay;
  assert(fake.streamCreate(&relay->stream)==flagcxSuccess);
  assert(fake.eventCreate(&relay->event,flagcxEventDisableTiming)==flagcxSuccess);
  relay->counted=true;op.connection->relayActiveOps=1;
  const auto stream=relay->stream;const auto event=relay->event;
  for(int i=0;i<120;++i){
   relay->requestId=i+1;relay->offset=123;
   assert(flagcxNetCleanupRelaySendOp(&op)==flagcxSuccess);
   assert(op.relaySendState==relay && relay->stream==stream && relay->event==event);
   assert(relay->offset==0 && relay->requestId==0 && op.connection->relayActiveOps==1);
  }
  relay->phase=1;assert(flagcxNetCleanupRelaySendOp(&op)==flagcxInProgress);
  relay->phase=0;op.prepared=false;
  assert(flagcxNetCleanupRelaySendOp(&op)==flagcxSuccess);
  assert(op.relaySendState==nullptr && op.connection->relayActiveOps==0);
 }
 {
  flagcxIpcRegInfo existing{},*out=nullptr;flagcxProxyConnector connector{};int buffer;
  existing.peerRank=7;existing.allocationBase=&buffer;existing.allocationSize=123;
  existing.ipcProxyconn=&connector;existing.impInfo.importedBase=(void*)0xabc;
  const auto records=registrationAllocs;
  for(int i=0;i<2;++i){
   assert(prepareRegistrationRecord(&existing,&out,1,nullptr,0,nullptr,false)==flagcxSuccess);
   assert(out==&existing && registrationAllocs==records);
   assert(out->peerRank==7 && out->allocationBase==&buffer && out->allocationSize==123);
   assert(out->ipcProxyconn==&connector && out->impInfo.importedBase==(void*)0xabc);
  }
  assert(prepareRegistrationRecord(nullptr,&out,3,&buffer,64,&connector,true)==flagcxSuccess);
  assert(registrationAllocs==records+1 && out!=&existing && out->peerRank==3);
  assert(out->allocationBase==&buffer && out->ipcProxyconn==&connector && out->sameProcess);
  free(out);out=nullptr;failRegistrationAlloc=true;
  assert(prepareRegistrationRecord(nullptr,&out,3,&buffer,64,&connector,true)==flagcxSystemError);
  assert(!out);failRegistrationAlloc=false;
 }
 {
  // Real IPC prepare/refresh on BOTH endpoints. Only the sender recompiles.
  flagcxHeteroComm comm[2]{};comm[0].rank=0;comm[1].rank=1;
  flagcxProxyConnection connections[3][2]{};int buffers[2][32]{};
  for(int peerRank=1;peerRank<=3;++peerRank)for(int channel=1;channel<=3;++channel){
   comm[1].rank=peerRank;
   auto&cs=connections[channel-1][0];auto&cr=connections[channel-1][1];
   flagcxProxyOp send{},recv{};
   send.rank=0;send.root=peerRank;send.pattern=flagcxPatternSend;send.connection=&cs;
   recv.rank=peerRank;recv.root=0;recv.pattern=flagcxPatternRecv;recv.connection=&cr;
   send.channelId=recv.channelId=channel;send.dtype=recv.dtype=flagcxFloat32;
   auto prepare=[&](flagcxProxyOp&op,int endpoint,size_t bytes,flagcxDataType_t dtype=flagcxFloat32){
    op.dtype=dtype;op.nbytes=bytes;op.prepareMode=flagcxProxyPrepareMode::Resources;
    return flagcxP2pPrepareProxyOp(&comm[endpoint],&op,buffers[endpoint],bytes,endpoint?0:peerRank,dtype);
   };
   auto execute=[&]{flagcxP2pRefreshPreparedSlots(&send);flagcxP2pRefreshPreparedSlots(&recv);
    assert(send.args.p2pOpHash==recv.args.p2pPeerOpHash);
    assert(send.args.p2pPeerOpHash==recv.args.p2pOpHash);
    assert(send.args.p2pSlotIdx==recv.args.p2pPeerSlotIdx);
    assert(send.args.p2pPeerSlotIdx==recv.args.p2pSlotIdx);};
   assert(prepare(send,0,64)==flagcxSuccess && prepare(recv,1,64)==flagcxSuccess);
   execute();auto previous=send.args.p2pOpHash;
   for(int i=0;i<4;++i)assert(prepare(send,0,64)==flagcxSuccess);
   assert(send.args.p2pOpHash==previous); // Capture does not consume an ordinal.
   failBufferRegistration=true;assert(prepare(send,0,64)==flagcxSystemError);
   failBufferRegistration=false;assert(prepare(send,0,64)==flagcxSuccess);
   execute();assert(send.args.p2pOpHash==previous+1);
   // Ordinary operation prepares consume one ID, interleaved with replay.
   send.prepareMode=recv.prepareMode=flagcxProxyPrepareMode::Invocation;
   assert(flagcxP2pPrepareProxyOp(&comm[0],&send,buffers[0],64,peerRank,flagcxFloat32)==flagcxSuccess);
   assert(flagcxP2pPrepareProxyOp(&comm[1],&recv,buffers[1],64,0,flagcxFloat32)==flagcxSuccess);
   assert(send.args.p2pOpHash==recv.args.p2pPeerOpHash);
   assert(prepare(send,0,64)==flagcxSuccess);execute();
   assert(prepare(send,0,128)==flagcxSuccess && prepare(recv,1,128)==flagcxSuccess);execute();
   assert(prepare(send,0,128,flagcxFloat16)==flagcxSuccess && prepare(recv,1,128,flagcxFloat16)==flagcxSuccess);execute();
   // Seeding both keys in prepare keeps the first execution allocation-free.
   assert(prepare(send,0,256)==flagcxSuccess && prepare(recv,1,256)==flagcxSuccess);
   const auto cpu=cpuAllocations.load();execute();assert(cpuAllocations.load()==cpu);
  }
 }
 {
  Fixture f;flagcxProxyOp op{};op.rank=0;op.root=1;op.channelId=2;
  op.nbytes=64;op.dtype=flagcxFloat32;op.pattern=flagcxPatternSend;
  op.connection=&f.connections[2][1];op.prepareMode=flagcxProxyPrepareMode::Resources;
  for(int i=0;i<3;++i)assert(flagcxNetPrepareProxyOp(&f.comm,&op,f.buffer,64,1,flagcxFloat32)==flagcxSuccess);
  assert(op.connection->collGeneration==0 && !op.args.collTransport.initialized);
  op.prepareMode=flagcxProxyPrepareMode::Invocation;
  assert(flagcxNetPrepareProxyOp(&f.comm,&op,f.buffer,64,1,flagcxFloat32)==flagcxSuccess);
  assert(op.connection->collGeneration==1 && op.args.collTransport.generation==1);
  assert(flagcxTransportResetPreparedProxyOp(&op)==flagcxSuccess);
  assert(op.connection->collGeneration==2 && op.args.collTransport.generation==2);
 }
 assert(streamValueBufferPool.clear()==flagcxSuccess);
 assert(created==destroyed && events.empty());
}
'''


class PreparedGroupsTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which('c++'), 'C++ compiler required')
    def test_production_groups_replay_and_retire_without_resource_growth(self):
        json_include = Path(os.environ.get('FLAGCX_TEST_JSON_INCLUDE', ROOT/'third-party/json/single_include'))
        if not (json_include/'nlohmann/json.hpp').is_file():
            self.skipTest('nlohmann include directory required')
        close = (ROOT/'flagcx/core/init.cc').read_text()
        close = close[close.index('flagcxResult_t flagcxHeteroCommCloseRegistrations('):]
        self.assertLess(close.index('releaseUniRunnerPreparedGroups('), close.index('globalRegPool.releaseOwner('))
        self.assertLess(close.index('releaseUniRunnerPreparedGroups('), close.index('flagcxProxyCloseRelayImports('))
        proxy = (ROOT/'flagcx/core/proxy.cc').read_text()
        p2p = (ROOT/'flagcx/core/p2p.cc').read_text()
        transport = (ROOT/'flagcx/core/transport.cc').read_text()
        net = (ROOT/'flagcx/core/net.cc').read_text()
        runner = (ROOT/'flagcx/runner/uni_runner_impl.cc').read_text()
        allocation_start = p2p.index('      struct flagcxIpcRegInfo *newInfo = existingInfo;')
        allocation_end = p2p.index('      ret = globalRegPool.addP2pHandle', allocation_start)
        allocation = r'''
int registrationAllocs=0;bool failRegistrationAlloc=false;
void* registrationCalloc(size_t count,size_t size){++registrationAllocs;
 return failRegistrationAlloc?nullptr:std::calloc(count,size);}
flagcxResult_t prepareRegistrationRecord(flagcxIpcRegInfo*existingInfo,flagcxIpcRegInfo**out,
 int peerRank,void*allocationBase,size_t allocationSize,flagcxProxyConnector*proxyConn,bool sameProcess){
 flagcxResult_t ret=flagcxSuccess;
#define calloc registrationCalloc
''' + p2p[allocation_start:allocation_end] + r'''
#undef calloc
 *out=newInfo;return flagcxSuccess;
fail:return ret;
}
'''
        relay_start = net.index('struct flagcxNetRelaySendState {')
        relay_end = net.index('\n};', relay_start) + 3
        pieces = [allocation, net[relay_start:relay_end], function(net, 'flagcxResult_t flagcxNetCleanupRelaySendOp('),
                  p2p[p2p.index('static std::map<std::pair<uintptr_t'):p2p.index('\nvoid setP2pSlotInfo')],
                  function(p2p, 'static flagcxResult_t reserveScopedP2pSlots('),
                  function(p2p, 'void flagcxP2pRefreshPreparedSlots('),
                  function(p2p, 'flagcxResult_t flagcxP2pPrepareProxyOp('),
                  function(net, 'flagcxResult_t flagcxNetPrepareProxyOp('),
                  function(transport, 'flagcxResult_t flagcxTransportResetPreparedProxyOp(')]
        for name in ('static flagcxResult_t SaveProxy(', 'flagcxResult_t flagcxProxySavePreparedOps(',
                     'flagcxResult_t flagcxProxySaveOp(', 'static void proxyTransportRetired(',
                     'static flagcxResult_t proxyRetireAccepted(', 'static void proxyRecordRetirementError(',
                     'static void proxyCheckNotificationError(', 'static void flagcxProxyRetireOp(',
                     'static void flagcxProxyDrainDeferredRelayOps('):
            pieces.append(function(proxy, name))
        includes = sorted({str(p.parent) for p in (ROOT/'flagcx').rglob('*.h')})
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp); cpp = tmp/'prepared.cc'; exe = tmp/'prepared'
            runner_functions = '\n'.join(function(runner, name) for name in (
                'static inline void *getDagNodeFlag(',
                'static inline flagcxStream_t\ngetDagNodeExecutionStream(',
                'static flagcxResult_t retirePreparedUniRunnerP2p(',
                'static flagcxResult_t retirePreparedUniRunnerGroups(',
                'flagcxResult_t releaseUniRunnerPreparedGroups(',
                'static flagcxResult_t buildUniRunnerHostGroup(',
                'static flagcxResult_t prepareUniRunnerHostGroups(',
                'static flagcxResult_t submitStaticHostDag(',
                'flagcxResult_t submitUniRunnerPreparedAllGather('))
            main = MAIN.replace('/* P2P_AND_COMMAND_IMPLEMENTATIONS */', runner_functions)
            cpp.write_text(HARNESS+'\n'.join(pieces)+'\n#include "'+str(ROOT/'flagcx/core/group.cc')+'"\n'+main)
            command = ['c++', '-include', 'cstddef', '-include', 'cstdint', '-std=c++17', '-pthread', '-I'+str(json_include),
                       *['-I'+p for p in includes], str(cpp), str(ROOT/'flagcx/core/launch_kernel.cc'),
                       str(ROOT/'flagcx/core/coll_proxy_transport.cc'), str(ROOT/'flagcx/adaptor/net/net_transport.cc'),
                       '-o', str(exe)]
            if os.uname().sysname == 'Darwin':
                shim = tmp/'shim.h'; shim.write_text('#ifdef __APPLE__\ntypedef struct { unsigned long bits[16]; } cpu_set_t;\n#endif\n')
                # Avoid defining the shim twice in the harness translation unit.
                cpp.write_text(cpp.read_text().replace('#ifdef __APPLE__\ntypedef struct { unsigned long bits[16]; } cpu_set_t;\n#endif', ''))
                command[1:1] = ['-include', str(shim)]
            if os.environ.get("FLAGCX_TEST_ASAN"):
                command[1:1] = ["-fsanitize=address", "-g"]
            compiled = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            ran = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
            self.assertEqual(ran.returncode, 0, ran.stderr)


if __name__ == '__main__':
    unittest.main()
