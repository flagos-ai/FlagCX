"""Exercise the actual cached initializer with resolved algorithms and cache stubs."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]

STUBS = r'''
#include <cassert>
#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include "uni_runner_algorithm.h"
struct uniRunnerDagCacheKey {};
struct uniRunnerDagRuntimeBindings {};
using flagcxStream_t=void*;
constexpr int uniRunnerDagNodeTypeP2p=1,uniRunnerDagNodeTypeRed=2,uniRunnerDagNodeTypeGemm=3,
    uniRunnerDagNodeTypeCpy=4,uniRunnerDagNodeTypeIpc=5,uniRunnerDagNodeTypeRingStep=6;
constexpr int uniRunnerDagCommIpc=0,uniRunnerDagCommNet=1;
struct Op {int channelId=0;};
struct uniRunnerDagNode {int nodeType,commDomain;struct{struct{int numOps=0;Op*ops=nullptr;}p2p;}nodeData;};
struct Prepared {bool laneStreams=false,groupsRetiring=false;uint32_t laneMask=0;void*streams[32]={};void*done[32]={};};
uniRunnerDagNode nodes[]={{uniRunnerDagNodeTypeP2p,uniRunnerDagCommIpc,{}},
                        {uniRunnerDagNodeTypeP2p,uniRunnerDagCommNet,{}}};
struct flagcxUniRunnerState {
  Prepared*prepared=nullptr;uint64_t resourceBuilds[5]={};
  struct { bool staticValidated=false,hasGemm=true; int numIpcNodes=0; } dagPlan;
  int numDagNodes=0; uniRunnerDagNode*dagNodes=nullptr;
  bool redSliceWorkersEnabled=false;
  flagcxStream_t netCommStream=nullptr,ipcCommStream=nullptr,redStream=nullptr,cpyStream=nullptr;
};
const char* flagcxGetEnv(const char* name) { return std::getenv(name); }
int builds=0,persists=0,prepares=0,launches=0,cleanups=0,resets=0;
int streamCreates=0;
bool cacheHasNet=false,failStream=false,nullStream=false;
struct Adaptor {
  flagcxResult_t eventCreate(void**event,int){*event=(void*)1;return flagcxSuccess;}
  flagcxResult_t streamCreate(flagcxStream_t* stream) {
    ++streamCreates;
    if(failStream)return flagcxSystemError;
    if(!nullStream)*stream=reinterpret_cast<void*>(uintptr_t(100+streamCreates));
    return flagcxSuccess;
  }
} adaptor;
constexpr int flagcxEventDisableTiming=0;
Adaptor*deviceAdaptor=&adaptor;
flagcxResult_t loadResult=flagcxSuccess;
bool cacheHit=false;
std::string warning;
void warn(const char* format,...) {
  char buffer[512]; va_list args; va_start(args,format);
  vsnprintf(buffer,sizeof(buffer),format,args); va_end(args); warning=buffer;
}
#define WARN(...) warn(__VA_ARGS__)
#define TRACE(...) do{}while(0)
#define FLAGCXCHECK(expr) do { auto result=(expr); if(result!=flagcxSuccess)return result; } while(0)
flagcxResult_t tryLoadCachedUniRunnerDag(flagcxUniRunnerState*state,const uniRunnerDagCacheKey&,
    const uniRunnerDagRuntimeBindings&,bool* hit) {
  *hit=cacheHit;
  if(cacheHit){state->dagNodes=nodes;state->numDagNodes=cacheHasNet?2:1;}
  return loadResult;
}
flagcxResult_t applyUniRunnerDagLaunchShape(flagcxUniRunnerState*) { ++launches; return flagcxSuccess; }
flagcxResult_t cleanupDagScheduler(flagcxUniRunnerState*) { ++cleanups; return flagcxSuccess; }
void resetDagSchedulerRuntimeState(flagcxUniRunnerState*) { ++resets; }
flagcxResult_t prepareUniRunnerDagExecutionPlan(flagcxUniRunnerState*) { ++prepares; return flagcxSuccess; }
flagcxResult_t cacheBuiltUniRunnerDag(flagcxUniRunnerState*,const uniRunnerDagCacheKey&,
    const uniRunnerDagRuntimeBindings&) { ++persists; return flagcxSuccess; }
unsigned long getUniRunnerDagPatternHash(const uniRunnerDagCacheKey&) { return 123; }
void reset() {
  builds=persists=prepares=launches=cleanups=resets=streamCreates=0;
  failStream=nullStream=false; warning.clear();
}
struct uniRunnerDagAlgorithmConfig {};
using flagcxComm_t=void*;
constexpr int flagcxCommOpAllGather=1,flagcxCommOpReduceScatter=2,flagcxFloat32=7,flagcxRedNoOp=0,flagcxSum=1;
std::string getUniRunnerDagCacheDirFromEnv(){return "cache";}
template<class... A>uniRunnerDagCacheKey makeUniRunnerDagCacheKey(A...){return {};}
template<class... A>flagcxResult_t validateUniRunnerFusedDagKey(A...){return flagcxSuccess;}
'''

MAIN = r'''
int main() {
  struct Case { const char* selector; UniRunnerAlgorithm selected; };
  const Case cases[]={{"4",uniRunnerAlgorithmRingAG},{"0x4",uniRunnerAlgorithmRingAG},
    {"04",uniRunnerAlgorithmRingAG},{"6",uniRunnerAlgorithmSlicedAR},
    {"0x6",uniRunnerAlgorithmSlicedAR},{"06",uniRunnerAlgorithmSlicedAR},
    {"7",uniRunnerAlgorithmGroupedAG},{"0x7",uniRunnerAlgorithmGroupedAG},
    {"07",uniRunnerAlgorithmGroupedAG},{nullptr,uniRunnerAlgorithmGroupedAG},
    {"",uniRunnerAlgorithmGroupedAG}};
  for(const auto& test:cases) {
    if(test.selector) setenv("FLAGCX_UNIRUNNER_ALGO",test.selector,1);
    else unsetenv("FLAGCX_UNIRUNNER_ALGO");
    const bool ag=test.selected==uniRunnerAlgorithmGroupedAG;
    UniRunnerAlgorithm selected;
    assert(resolveUniRunnerAlgorithm(ag?uniRunnerAlgorithmGroupedAG:uniRunnerAlgorithmRingAR,
        ag?uniRunnerAlgorithmGroupedAG:uniRunnerAlgorithmRingAR,
        ag?uniRunnerAlgorithmP2pAG:uniRunnerAlgorithmSlicedAR,&selected)==flagcxSuccess);
    assert(selected==test.selected);
    const auto algo=selected==uniRunnerAlgorithmRingAG?uniRunnerDagAlgoRingAG:
        selected==uniRunnerAlgorithmSlicedAR?uniRunnerDagAlgoSlicedAR:uniRunnerDagAlgoGroupedAG;
    auto initialize=[&](flagcxUniRunnerState* state) {
      return initUniRunnerStateCached(state,algo,uniRunnerDagCacheKey{},
          uniRunnerDagRuntimeBindings{},[](){++builds;return flagcxSuccess;});
    };
    // A missing file, invalid file or mismatched file must not build/cache legacy DAGs.
    setenv("FLAGCX_UNIRUNNER_TOPOLOGY_FILE","plan.json",1);
    for(auto result:{flagcxSuccess,flagcxInvalidArgument,flagcxInvalidUsage}) {
      reset(); loadResult=result; cacheHit=false;
      flagcxUniRunnerState state;
      assert(initialize(&state)==flagcxInvalidUsage);
      assert(builds==0 && persists==0 && prepares==0 && launches==0);
      assert(!state.dagPlan.staticValidated);
      assert(cleanups==(result!=flagcxSuccess) && resets==cleanups);
      assert(warning.find(uniRunnerDagAlgoTypeToString(algo))!=std::string::npos);
      assert(warning.find("hash=123")!=std::string::npos);
    }
    // Successfully loaded, validated topology DAGs retain their normal hit path.
    reset(); loadResult=flagcxSuccess; cacheHit=true;
    flagcxUniRunnerState hit;
    assert(initialize(&hit)==flagcxSuccess);
    assert(builds==0 && persists==0 && launches==1 && warning.empty());
    // Without a topology request, cache misses/errors still rebuild legacy DAGs.
    for(const char* path:{static_cast<const char*>(nullptr),""}) {
      if(path) setenv("FLAGCX_UNIRUNNER_TOPOLOGY_FILE",path,1);
      else unsetenv("FLAGCX_UNIRUNNER_TOPOLOGY_FILE");
      for(auto result:{flagcxSuccess,flagcxInvalidArgument}) {
        reset(); loadResult=result; cacheHit=false;
        flagcxUniRunnerState state;
        assert(initialize(&state)==flagcxSuccess);
        assert(builds==1 && persists==1 && prepares==1 && launches==1);
        assert(state.dagPlan.staticValidated && warning.empty());
      }
    }
  }
  // Use the resolved algorithm, even if the environment still says "6".
  setenv("FLAGCX_UNIRUNNER_ALGO","6",1);
  setenv("FLAGCX_UNIRUNNER_TOPOLOGY_FILE","plan.json",1);
  for(auto algo:{uniRunnerDagAlgoLocRed,uniRunnerDagAlgoRingAR,
      uniRunnerDagAlgoGroupedAR,uniRunnerDagAlgoIpcRingAR,uniRunnerDagAlgoRingRS,
      uniRunnerDagAlgoTreeRed}) {
    reset(); loadResult=flagcxSuccess; cacheHit=false;
    flagcxUniRunnerState state;
    assert(initUniRunnerStateCached(&state,algo,uniRunnerDagCacheKey{},
        uniRunnerDagRuntimeBindings{},[](){++builds;return flagcxSuccess;})==flagcxSuccess);
    assert(builds==1 && persists==1);
  }
  unsetenv("FLAGCX_UNIRUNNER_TOPOLOGY_FILE");
  for(auto algo:{uniRunnerDagAlgoRingAG,uniRunnerDagAlgoSlicedAR,uniRunnerDagAlgoGroupedAG}) {
    auto initialize=[&](flagcxUniRunnerState* state) {
      return initUniRunnerStateCached(state,algo,uniRunnerDagCacheKey{},
          uniRunnerDagRuntimeBindings{},[&](){
            ++builds;state->dagNodes=nodes;state->numDagNodes=2;return flagcxSuccess;
          });
    };
    reset(); cacheHasNet=true; cacheHit=true; loadResult=flagcxSuccess;
    flagcxUniRunnerState first;
    assert(initialize(&first)==flagcxSuccess);
    assert(first.netCommStream!=nullptr && streamCreates==1 && builds==0);
    assert(getDagNodeExecutionStream(&first,&nodes[1])==first.netCommStream);
    auto existing=first.netCommStream;
    assert(initialize(&first)==flagcxSuccess);
    assert(first.netCommStream==existing && streamCreates==1);
    // A new invocation materializing the same cached DAG still needs its stream.
    flagcxUniRunnerState next;
    assert(initialize(&next)==flagcxSuccess && streamCreates==2);
    assert(next.netCommStream!=nullptr);
    for(bool hit:{false,true}) {
      reset();cacheHit=hit;failStream=true;
      flagcxUniRunnerState failed;
      assert(initialize(&failed)==flagcxSystemError);
      assert(failed.netCommStream==nullptr && streamCreates==1 && launches==0 && persists==0);
      reset();cacheHit=hit;
      flagcxUniRunnerState valid;
      assert(initialize(&valid)==flagcxSuccess && streamCreates==1);
      assert(valid.netCommStream!=nullptr && persists==!hit);
    }
    reset();cacheHit=true;nullStream=true;
    flagcxUniRunnerState broken;
    assert(initialize(&broken)==flagcxInternalError && launches==0);
    // An IPC-only cached DAG allocates no NET stream.
    reset();cacheHasNet=false;
    flagcxUniRunnerState ipc;
    assert(initialize(&ipc)==flagcxSuccess && streamCreates==0 && ipc.netCommStream==nullptr);
  }
  // Fused DAGs use the same resource preparation, including error propagation.
  for(auto algo:{uniRunnerDagAlgoAllGatherGemm,uniRunnerDagAlgoGemmReduceScatter}) {
    auto fused=[&](flagcxUniRunnerState* state) {
      return loadUniRunnerFusedDag(state,algo,uniRunnerDagAlgorithmConfig{},16,
          uniRunnerDagRuntimeBindings{},reinterpret_cast<void*>(1));
    };
    reset();cacheHasNet=true;cacheHit=true;loadResult=flagcxSuccess;
    flagcxUniRunnerState state;
    assert(fused(&state)==flagcxSuccess && streamCreates==1 && state.netCommStream!=nullptr);
    assert(fused(&state)==flagcxSuccess && streamCreates==1);
    reset();failStream=true;
    flagcxUniRunnerState failed;
    assert(fused(&failed)==flagcxSystemError && launches==0);
    reset();cacheHasNet=false;
    flagcxUniRunnerState ipc;
    assert(fused(&ipc)==flagcxSuccess && streamCreates==0);
  }
}
'''


class TopologyFallbackTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("c++"), "C++ compiler required")
    def test_actual_cached_initializer_requires_resolved_topology_algorithms(self):
        source = (ROOT / "flagcx/runner/uni_runner_impl.cc").read_text()
        start = source.index("template <typename BuildFn>\nstatic flagcxResult_t initUniRunnerStateCached(")
        initializer = source[start:source.index("\nflagcxResult_t validateUniRunnerDagTemplateBindings(", start)]
        start = source.index("static flagcxResult_t\nprepareUniRunnerDagStreams(")
        streams = source[start:source.index("\n}", start) + 2]
        start = source.index("static inline flagcxStream_t\ngetDagNodeExecutionStream(")
        execution_stream = source[start:source.index("\n}", start) + 2]
        start = source.index("flagcxResult_t\nloadUniRunnerFusedDag(")
        fused = source[start:source.index("\n}", start) + 2]
        source = (ROOT / "flagcx/runner/include/uni_runner_impl.h").read_text()
        start = source.index("typedef enum {\n  uniRunnerDagAlgoDummy")
        algorithms = source[start:source.index("} uniRunnerDagAlgoType;", start) + len("} uniRunnerDagAlgoType;")]
        source = (ROOT / "flagcx/runner/include/uni_runner_helper.h").read_text()
        start = source.index("inline const char *uniRunnerDagAlgoTypeToString(")
        names = source[start:source.index("\n}", start) + 2]
        source = (ROOT / "flagcx/runner/uni_runner.cc").read_text()
        start = source.index("flagcxResult_t flagcxReadUniRunnerAlgorithm(")
        parser = source[start:source.index("\nstatic int resolveUniRunnerGroupedAGGroupSize", start)]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "flagcx.h").write_text(
                "#pragma once\n#include <cstdint>\nenum flagcxResult_t { flagcxSuccess, flagcxInvalidArgument, flagcxInvalidUsage, flagcxSystemError, flagcxInternalError, flagcxInProgress };\n")
            cpp, binary = directory / "fallback.cc", directory / "fallback"
            cpp.write_text(STUBS + algorithms + names + parser + execution_stream + streams + initializer + fused + MAIN)
            compiled = subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                "-I", str(directory), "-I", str(ROOT / "flagcx/runner/include"), str(cpp), "-o", str(binary)],
                capture_output=True, text=True)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            result = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
