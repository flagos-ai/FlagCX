"""Inject unfinished group retirement into the production DAG lifecycle."""
import shutil
import unittest

import test_unirunner_prepared_runtime as runtime


STUBS = r'''
const char*flagcxGetEnv(const char*){return nullptr;}
static flagcxResult_t applyUniRunnerDagLaunchShape(flagcxUniRunnerState*){return flagcxSuccess;}
static flagcxResult_t prepareUniRunnerDagExecutionPlan(flagcxUniRunnerState*){return flagcxSuccess;}
static flagcxResult_t cacheBuiltUniRunnerDag(const flagcxUniRunnerState*,const uniRunnerDagCacheKey&,
 const uniRunnerDagRuntimeBindings&){return flagcxSuccess;}
static void resetDagSchedulerRuntimeState(flagcxUniRunnerState*){assert(false);}
flagcxResult_t flagcxPreparedGroupReplay(flagcxPreparedGroup*,flagcxStream_t){assert(false);return flagcxSuccess;}
static flagcxResult_t launchHostDagNode(flagcxUniRunnerState*,flagcxHeteroComm_t,uniRunnerDagNode*){
 assert(false);return flagcxSuccess;
}
'''

MAIN = r'''
int main(){
 adaptor.streamCreate=createStream;adaptor.streamDestroy=destroyStream;adaptor.streamSynchronize=syncStream;
 adaptor.eventCreate=createEvent;adaptor.eventDestroy=destroyEvent;adaptor.eventRecord=recordEvent;
 adaptor.streamWaitEvent=waitEvent;adaptor.deviceMalloc=alloc;adaptor.deviceFree=release;
 adaptor.setDevice=setDevice;adaptor.hostGetDevicePointer=alias;
 flagcxComm comm{};flagcxHeteroComm hetero{};flagcxProxyState proxy{};
 comm.heteroComm=&hetero;hetero.proxyState=&proxy;
 auto&state=proxy.uniRunnerState;flagcxStream_t caller{};createStream(&caller);
 char a[64],b[64];uniRunnerDagCacheKey key{};key.count=16;
 uniRunnerDagRuntimeBindings binding{};binding.inputBase=a;binding.inputBytes=64;
 // poll-pending, destroy-pending, and explicit error all retain the owner.
 for(int fault=0;fault<3;++fault){
  {uniRunnerHostGuard owner(state.hostOwner);
   assert(initUniRunner(&comm,caller,owner,true)==flagcxSuccess);
   bool hit=false;assert(tryLoadCachedUniRunnerDag(&state,key,binding,&hit)==flagcxSuccess && hit);
   assert(finishUniRunnerInvocation(&comm,flagcxSuccess,owner)==flagcxSuccess);
  }
  auto*p=state.prepared;auto*nodes=state.dagNodes;auto templateOwner=p->compiled;
  auto*g0=new flagcxPreparedGroup{0};auto*g1=new flagcxPreparedGroup{1};auto*g2=new flagcxPreparedGroup{2};
  p->groups={g0,g1,g2};p->groupsReady=true;
  p->commands.push_back({uniRunnerHostCommandType::Group,caller,true});p->commands.back().group=g0;
  const auto expected=fault==2?flagcxRemoteError:flagcxInProgress;
  if(fault==0)g1->poll=expected;else g1->destruction=expected;
  destroyedGroups.clear();
  // Rebinding stops before nodes, events, scratch or template ownership change.
  auto changed=binding;changed.inputBase=b;bool hit=true;
  assert(tryLoadCachedUniRunnerDag(&state,key,changed,&hit)==expected && !hit);
  assert(p->groupsRetiring && p->groups.size()==3 && !p->groups[0] && p->groups[1]==g1 && p->groups[2]==g2);
  assert(destroyedGroups==std::vector<int>{0});
  assert(p->bindings.inputBase==a && state.dagNodes==nodes && p->compiled==templateOwner);
  // Neither identical nor different cache keys may reuse the stale commands.
  for(int i=0;i<3;++i){
   auto next=key;next.count+=i;
   assert(tryLoadCachedUniRunnerDag(&state,next,i?changed:binding,&hit)==flagcxInProgress);
   bool built=false;
   assert(initUniRunnerStateCached(&state,uniRunnerDagAlgoRingAG,next,changed,[&]{built=true;return flagcxSuccess;})==flagcxInProgress);
   assert(!built && state.dagNodes==nodes);
   assert(submitStaticHostDag(&state,&hetero)==flagcxInvalidUsage);
   assert(beginPreparedUniRunner(&state)==flagcxInvalidUsage);
   assert(cleanupUniRunner(&comm)==expected);
   assert(state.prepared==p && state.dagNodes==nodes && p->commands.size()==1);
   assert(destroyedGroups==std::vector<int>{0} && state.hostOwner==0);
  }
  uint64_t counts[5]{};bool ready=true;int lanes=0;
  assert(flagcxUniRunnerResourceSnapshot(&comm,counts,&ready,&lanes)==flagcxSuccess && !ready);
  // New DAG calls (including algorithm changes) retry retirement before reuse.
  {uniRunnerHostGuard owner(state.hostOwner);
   assert(initUniRunner(&comm,caller,owner,true)==expected && state.prepared==p);
  }
  g1->poll=g1->destruction=flagcxSuccess;
  {uniRunnerHostGuard owner(state.hostOwner);
   assert(initUniRunner(&comm,caller,owner,true)==flagcxSuccess);
   assert((destroyedGroups==std::vector<int>{0,1,2}));
   bool loaded=false;assert(tryLoadCachedUniRunnerDag(&state,key,changed,&loaded)==flagcxSuccess && loaded);
   assert(!state.prepared->groupsRetiring && state.prepared->bindings.inputBase==b);
   assert(finishUniRunnerInvocation(&comm,flagcxSuccess,owner)==flagcxSuccess);
  }
  assert(cleanupUniRunner(&comm)==flagcxSuccess && !state.prepared);
  assert(events.empty() && memory.empty() && streams.size()==1);
 }
 destroyStream(caller);assert(streams.empty());
}
'''


class RetirementTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which('c++'), 'C++ compiler required')
    def test_partial_retirement_blocks_replay_fallback_and_releases_once(self):
        # This helper compiles the actual production cleanup/cache/replay code.
        fixture = runtime.PreparedRuntimeTest()
        fixture.compile_runtime(runtime.HARNESS+STUBS, MAIN, (
            'template <typename BuildFn>\nstatic flagcxResult_t initUniRunnerStateCached(',
            'static flagcxResult_t submitStaticHostDag('))


if __name__ == '__main__':
    unittest.main()
