"""Verified rail policy, independent probe orchestration and real C++ route selection."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / '.github/scripts/ci'))
from unirunner_perf_matrix import make_manifest, command_for, validate_config
from unirunner_perf_network import resolve_bindings
from unirunner_perf_routes import verify_routes, pair_command
from check_unirunner_perf_results import route_tree, validate_pair, validate_route_artifacts, validate_native_rdma_log
from test_unirunner_perf_network import fixture
from run_unirunner_perf import verify_native_network
from test_unirunner_perf_ci import measurement_log
import prepare_hygon_native_net as plugin


def evidence(ports, sender):
    src, dst = ports[sender], ports[1-sender]
    return 'FLAGCX_PERF_NET_PAIR '+json.dumps(dict(sender=sender, send_hca=src['hca'], recv_hca=dst['hca'],
        send_port=src['port'], recv_port=dst['port'], send_guid=str(100+int(src['hca'][-1])),
        recv_guid=str(100+int(dst['hca'][-1])), bytes=65536, verified=True))+'\n'


class VerifiedRailTest(unittest.TestCase):
    def config(self):
        return yaml.safe_load((ROOT/'.github/configs/hygon.yml').read_text())['unirunner_perf']

    def test_pools_validation_and_probe_commands(self):
        for pools in [[['shca_0'], ['shca_0']], [[], ['shca_2']], [[[]], ['shca_2']], 'bad']:
            config = self.config(); config['network_binding']['node_hcas'] = pools
            with self.assertRaises(ValueError): validate_config('hygon', config)
        with tempfile.TemporaryDirectory() as tmp:
            config=self.config(); sysroot, inventory, names=fixture(Path(tmp),config)
            plan=make_manifest('hygon',resolve_bindings(config,inventory,sysroot),'smoke','simulated-2x4')
            nodes=plan['config']['resolved_network_binding']['nodes']
            ports=[nodes[0]['hcas'][0], nodes[1]['hcas'][1]]
            cmd=pair_command(plan['runs'][0],plan,Path(tmp),ports,1)
            self.assertEqual(cmd.count('-np'),2)
            self.assertEqual([cmd[i+1] for i,x in enumerate(cmd) if x=='-np'],['1','1'])
            self.assertIn('FLAGCX_IB_HCA==shca_0:1',cmd)
            self.assertIn('FLAGCX_IB_HCA==shca_3:1',cmd)
            self.assertEqual(cmd.count('--sender'),2)
            (sysroot/'class/infiniband/shca_1/ports/1/state').write_text('1: DOWN')
            with self.assertRaisesRegex(ValueError,'missing/inactive'): resolve_bindings(config,inventory,sysroot)

    def test_bidirectional_probes_portability_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp); sysroot,inventory,_=fixture(out,self.config())
            plan=make_manifest('hygon',resolve_bindings(self.config(),inventory,sysroot),'smoke','simulated-2x4')
            calls=[]
            def invoke(cmd, **kwargs):
                hcas=[cmd[i+1] for i,x in enumerate(cmd) if x=='--hca']
                sender=int(cmd[cmd.index('--sender')+1]); calls.append((hcas,sender))
                self.assertEqual(kwargs['env']['FLAGCX_CI_MPI_TIMEOUT'],'45s')
                self.assertEqual(kwargs['env']['FLAGCX_CI_MPI_KILL_AFTER'],'5s')
                ports=[dict(hca=h,port=1) for h in hcas]
                good=set(hcas) in ({'shca_0','shca_3'},{'shca_1','shca_2'})
                if good: kwargs['stdout'].write(evidence(ports,sender))
                return subprocess.CompletedProcess(cmd,0 if good else 124)
            result=verify_routes(plan,out,invoke)
            self.assertEqual(len(calls),8)
            self.assertEqual(result['config']['verified_route_file'],'verified-routes.xml')
            self.assertNotIn('verified_route_file',plan['config'])
            validate_route_artifacts(result,out)
            uni=next(r for r in result['runs'] if r['runner']=='uni')
            cmd=command_for(uni,result,out/uni['case_id'])
            self.assertEqual(cmd.count('FLAGCX_INTERSERVER_ROUTE_FILE='+str((out/'verified-routes.xml').resolve())),2)
            moved=out/'moved';moved.mkdir()
            for f in out.iterdir():
                if f.is_file():shutil.copy2(f,moved/f.name)
            validate_route_artifacts(result,moved)
            pairfile=moved/'network-pairs.json'
            saved=json.loads(pairfile.read_text())
            for record in saved['records']:
                if record['status']=='PASS':
                    data=json.loads(record['evidence'].split(' ',1)[1]);data['send_guid']='999'
                    record['evidence']='FLAGCX_PERF_NET_PAIR '+json.dumps(data);break
            pairfile.write_text(json.dumps(saved))
            with self.assertRaises(ValueError):validate_route_artifacts(result,moved)
            pairs=json.loads((out/'network-pairs.json').read_text())['records']
            bad=deepcopy(pairs);bad[0]['ports']='invalid'
            with self.assertRaisesRegex(ValueError,'Invalid NET pair record'):
                route_tree(result['config']['resolved_network_binding']['nodes'],bad)
            bad=deepcopy(pairs);bad[0]['exit_code']=True
            with self.assertRaisesRegex(ValueError,'exit code'):
                route_tree(result['config']['resolved_network_binding']['nodes'],bad)
            with self.assertRaisesRegex(ValueError,'Incomplete'):route_tree(result['config']['resolved_network_binding']['nodes'],pairs[:-1])
            for record in pairs:
                if record['sender']==1: record['status']='FAIL'
            with self.assertRaisesRegex(ValueError,'bidirectionally'):route_tree(result['config']['resolved_network_binding']['nodes'],pairs)

    def test_native_rdma_evidence_distinguishes_local_and_cross_node_edges(self):
        good = ('NCCL INFO Using network SHCA\nNCCL INFO Using network Socket\n'
                'NCCL INFO Channel 00/0 : 3[77000] -> 4[85000] [send] via NET/SHCA/0\n')
        validate_native_rdma_log(good)
        for text in [good.replace('NET/SHCA', 'NET/Socket'), good.replace('4[85000]', '2[55000]'), '']:
            with self.assertRaises(ValueError): validate_native_rdma_log(text)

    def test_pair_result_identity_validation(self):
        ports=[dict(hca='shca_0',port=1),dict(hca='shca_3',port=1)]
        good=evidence(ports,0)
        validate_pair(good,ports,0)
        for text in [good+good, good.replace('true','false'),good.replace('65536','32'),
                     good.replace('shca_0','shca_1'),good.replace('"100"','"0"')]:
            with self.assertRaises(ValueError):validate_pair(text,ports,0)

    def test_native_socket_fallback_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);sysroot,inventory,_=fixture(out,self.config())
            plan=make_manifest('hygon',resolve_bindings(self.config(),inventory,sysroot),'smoke','simulated-2x4')
            def invoke(cmd,**kwargs):
                operation='allreduce' if any(x.endswith('/perf_allreduce') for x in cmd) else 'allgather'
                run=next(r for r in plan['runs'] if r['runner']=='homo' and r['collective']==operation)
                log=measurement_log(run)
                for rank in range(8):log=log.replace(f'pci=0000:{rank:02x}:00.0','pci='+inventory['devices'][rank]['pci'])
                # Counter evidence is auxiliary and can legitimately be absent.
                prefix,raw=log.split('FLAGCX_PERF_RESULT ');d=json.loads(raw)
                d['native_probe']=dict(status='UNAVAILABLE',scope='aggregate_port_data_activity',provider='sysfs_ib_port_data',
                    readable=False,unit_bytes=4,comm_bytes=65536,reason='missing',counters=[])
                kwargs['stdout'].write('NCCL INFO Using network Socket\n'+prefix+'FLAGCX_PERF_RESULT '+json.dumps(d)+'\n')
                return subprocess.CompletedProcess(cmd,0)
            with self.assertRaisesRegex(ValueError,'Socket fallback'):verify_native_network(plan,out,invoke)

    def test_vendor_plugin_search_and_missing_soname(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);lib=root/'lib';lib.mkdir();out=root/'native-net-plugin.env'
            with self.assertRaisesRegex(ValueError,'No loadable'):plugin.prepare(out,roots=[lib],environ={})
            candidate=lib/'librccl-net-shca.so';candidate.write_text('fixture')
            def invoke(cmd,**kwargs):
                self.assertEqual(Path(cmd[-1]),candidate.resolve())
                self.assertTrue(kwargs['env']['LD_LIBRARY_PATH'].startswith(str(lib.resolve())))
                return subprocess.CompletedProcess(cmd,0,'','')
            plugin.prepare(out,roots=[lib],environ={'LD_LIBRARY_PATH':'/sdk/lib'},invoke=invoke)
            self.assertIn('NCCL_NET_PLUGIN=shca',out.read_text())
            candidate.unlink();(lib/'librccl-net-shca.so.1').write_text('fixture')
            with self.assertRaisesRegex(ValueError,'No loadable'):
                plugin.prepare(out,roots=[lib],environ={},invoke=lambda *a,**kw:subprocess.CompletedProcess(a[0],0,'',''))


ROUTE_STUBS=r'''
#include <cassert>
#include <cstdint>
#include <map>
#define FLAGCX_TOPO_MAX_NODES 16
#define FLAGCX_TOPO_ID_SERVER_ID(id) ((id)>>32)
#define FLAGCXCHECK(x) do {auto r=(x);if(r!=flagcxSuccess)return r;}while(0)
constexpr int APU=0,NET=1,PATH_DIS=9,PATH_CCI=1,PATH_PXB=3,PATH_SYS=8;
enum flagcxResult_t {flagcxSuccess=0,flagcxInvalidArgument=1,flagcxNotSupported=2};
struct flagcxTopoPath {float bw=0;int type=PATH_DIS;};
struct flagcxTopoNode {uint64_t id=0;struct {int rank=0,dev=0,gdrSupport=0;} apu;
 struct {int dev=0,gdrSupport=0;uint64_t guid=0;float bw=0;} net;
 flagcxTopoPath* paths[2]={};};
struct Nodes {int count=0;flagcxTopoNode nodes[16];};
struct flagcxTopoServer {int serverId=0;Nodes nodes[2];};
struct flagcxInterServerRoute {float interBw=0;};
struct flagcxInterServerTopo {std::map<uint64_t,std::map<uint64_t,flagcxInterServerRoute*>> routeMap;};
flagcxResult_t flagcxTopoGetLocalNet(flagcxTopoServer* local,int rank,int*dev) {
 for(int i=0;i<local->nodes[APU].count;++i)if(local->nodes[APU].nodes[i].apu.rank==rank){
 *dev=local->nodes[NET].nodes[i].net.dev;return flagcxSuccess;}
 return flagcxNotSupported;
}
'''
ROUTE_MAIN=r'''
int main(){
 flagcxTopoServer local,remote;flagcxInterServerTopo routes;
 local.nodes[APU].count=2;local.nodes[NET].count=2;remote.serverId=1;
 remote.nodes[APU].count=1;remote.nodes[NET].count=1;
 auto&src=local.nodes[APU].nodes[0];auto&relay=local.nodes[APU].nodes[1];
 src.apu.rank=0;src.apu.dev=0;relay.apu.rank=1;relay.apu.dev=1;relay.apu.gdrSupport=1;
 flagcxTopoPath gpu[2],a[2],b[2];src.paths[APU]=gpu;src.paths[NET]=a;relay.paths[NET]=b;
 gpu[1].type=PATH_CCI;gpu[1].bw=100;
 for(int i=0;i<2;++i){auto&net=local.nodes[NET].nodes[i];net.net.guid=100+i;net.net.dev=i?3:9;
 net.net.gdrSupport=1;net.net.bw=50;a[i].type=i?PATH_SYS:0;a[i].bw=i?10:50;
 b[i].type=i?0:PATH_SYS;b[i].bw=i?50:10;}
 remote.nodes[APU].nodes[0].apu.rank=4;remote.nodes[APU].nodes[0].apu.dev=1;
 remote.nodes[NET].nodes[0].net.dev=17;remote.nodes[NET].nodes[0].net.guid=300;
 remote.nodes[NET].nodes[0].net.bw=50;
 flagcxInterServerRoute route;route.interBw=50;routes.routeMap[101][300]=&route;
 int dev=-1,rank=-1;
 assert(flagcxTopoSelectNetRoute(&local,&remote,&routes,0,4,17,&dev,&rank,0,false,true)==flagcxSuccess);
 assert(dev==3 && rank==0); // PXN disabled, SYS path and unprobed source GDR bit are valid for direct NET.
 assert(flagcxTopoSelectNetRoute(&local,&remote,&routes,0,4,17,&dev,&rank,0,true,true)==flagcxSuccess);
 assert(dev==3 && rank==1);
 routes.routeMap.clear();remote.serverId=0;
 assert(flagcxTopoSelectNetRoute(&local,&remote,&routes,0,4,17,&dev,&rank,4,false,true)==flagcxNotSupported);
 routes.routeMap[100][300]=&route;
 assert(flagcxTopoSelectNetRoute(&local,&remote,&routes,0,4,17,&dev,&rank,0,false,true)==flagcxSuccess);
 assert(dev==9 && rank==0);
}
'''

class RealRouteSelectorTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which('c++'),'C++ compiler required')
    def test_real_route_selector_direct_and_pxn(self):
        source=(ROOT/'flagcx/core/paths.cc').read_text()
        actual=source[source.index('static bool flagcxTopoApuCanUseNet'):source.index('flagcxResult_t flagcxTopoGetNetDev')]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cpp=root/'route.cc';cpp.write_text(ROUTE_STUBS+actual+ROUTE_MAIN)
            result=subprocess.run(['c++','-std=c++17',str(cpp),'-o',str(root/'route')],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            result=subprocess.run([str(root/'route')],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)



PAIR_MPI = r'''
#pragma once
#include <cstdlib>
#include <cstring>
constexpr int MPI_SUCCESS=0,MPI_COMM_WORLD=0,MPI_BYTE=0,MPI_INT=1,MPI_MIN=0;
#define MPI_IN_PLACE ((void*)1)
inline int MPI_Init(int*,char***){return 0;}
inline int MPI_Comm_rank(int,int*r){*r=0;return 0;}
inline int MPI_Comm_size(int,int*n){*n=2;return 0;}
inline int MPI_Abort(int,int code){std::exit(code);return code;}
inline int MPI_Bcast(void*,int,int,int,int){return 0;}
inline int MPI_Finalize(){return 0;}
inline int MPI_Allreduce(void*,void*,int,int,int,int){return 0;}
inline int MPI_Allgather(const void*src,int n,int,void*dst,int,int,int){
 memcpy(dst,src,n);memcpy((char*)dst+n,src,n);
 strcpy((char*)dst+n,"shca_3");
 // Identity has a fixed 128-byte name followed by uint64_t guid.
 *(uint64_t*)((char*)dst+n+128)=103;return 0;
}
'''
PAIR_PROVIDER = r'''
#include "flagcx_net.h"
#include "flagcx_net_adaptor.h"
#include "flagcx_device_adaptor.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
struct flagcxNetAdaptor* getNetAdaptor(int);
constexpr int RDMA=1;
inline flagcxResult_t gpuAlloc(void**p,size_t n,void*){*p=std::malloc(n);return flagcxSuccess;}
inline flagcxResult_t gpuFree(void*p,void*){std::free(p);return flagcxSuccess;}
inline flagcxResult_t gpuCopy(void*d,void*s,size_t n,flagcxMemcpyType_t,flagcxStream_t,void*){std::memcpy(d,s,n);return flagcxSuccess;}
inline flagcxResult_t gpuSync(){return flagcxSuccess;}
inline flagcxResult_t gpuPci(char*p,int n,int){std::snprintf(p,n,"0000:00:00.0");return flagcxSuccess;}
inline flagcxDeviceAdaptor*deviceAdaptor=[](){static flagcxDeviceAdaptor d={};d.gdrMemAlloc=gpuAlloc;d.gdrMemFree=gpuFree;d.deviceMemcpy=gpuCopy;d.deviceSynchronize=gpuSync;d.getDevicePciBusId=gpuPci;return &d;}();
inline flagcxResult_t gpuSet(int){return flagcxSuccess;}
extern "C" flagcxResult_t flagcxDeviceHandleInit(flagcxDeviceHandle_t*h){static flagcxDeviceHandle d={};d.setDevice=gpuSet;*h=&d;return flagcxSuccess;}
extern "C" flagcxResult_t flagcxDeviceHandleFree(flagcxDeviceHandle_t){return flagcxSuccess;}
inline flagcxResult_t success(){return flagcxSuccess;}
inline flagcxResult_t count(int*n){*n=1;return flagcxSuccess;}
inline flagcxResult_t properties(int,void*p){
 auto*props=(flagcxNetProperties_t*)p;props->name=(char*)"shca_0";props->port=1;
 props->guid=100;props->ptrSupport=FLAGCX_PTR_HOST|FLAGCX_PTR_CUDA;return flagcxSuccess;}
inline flagcxResult_t listen(int,void*,void**c){*c=(void*)1;return flagcxSuccess;}
inline flagcxResult_t connect(int,void*,void**c){*c=(void*)1;return flagcxSuccess;}
inline flagcxResult_t accept(void*,void**c){*c=(void*)1;return flagcxSuccess;}
inline flagcxResult_t reg(void*,void*,size_t,int,int,void**mr){*mr=(void*)1;return flagcxSuccess;}
inline flagcxResult_t dereg(void*,void*){return flagcxSuccess;}
inline flagcxResult_t close(void*){return flagcxSuccess;}
inline flagcxResult_t send(void*,void*,size_t,int,void*,void*,void**r){*r=(void*)1;return flagcxSuccess;}
inline flagcxResult_t recv(void*,int,void**p,size_t*n,int*,void**,void**,void**r){
 for(size_t i=0;i<*n;++i)((unsigned char*)*p)[i]=(i*17+32)%251;
 if(std::getenv("CORRUPT"))((unsigned char*)*p)[3]=0;
 *r=(void*)1;return flagcxSuccess;}
inline flagcxResult_t test(void*,int*done,int*bytes){*done=1;*bytes=65536;return flagcxSuccess;}
inline flagcxResult_t flush(void*,int,void**,int*,void**,void**r){*r=nullptr;return flagcxSuccess;}
inline flagcxNetAdaptor*getNetAdaptor(int){
 static flagcxNetAdaptor net={};net.name="IB";net.init=success;net.devices=count;net.getProperties=properties;
 net.listen=listen;net.connect=connect;net.accept=accept;net.regMr=reg;net.deregMr=dereg;
 net.closeSend=close;net.closeRecv=close;net.closeListen=close;net.isend=send;net.irecv=recv;net.test=test;net.iflush=flush;return &net;
}
'''

class RealPairProbeTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which('c++'),'C++ compiler required')
    def test_actual_probe_compiles_against_provider_abi_and_checks_payload(self):
        import os
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'mpi.h').write_text(PAIR_MPI);(root/'adaptor.h').write_text(PAIR_PROVIDER)
            binary=root/'pair'
            cmd=['c++','-std=c++17','-I',str(root),'-I',str(ROOT/'flagcx/include'),
                 '-I',str(ROOT/'flagcx/adaptor/include'),'-I',str(ROOT/'flagcx/core/include'),
                 str(ROOT/'test/perf/host_api/unirunner_perf_net_pair.cpp'),'-o',str(binary)]
            compiled=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(compiled.returncode,0,compiled.stderr)
            for sender in (0,1):
                args=[str(binary),'--hca','shca_0','--port','1','--sender',str(sender)]
                result=subprocess.run(args,capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stderr)
                ports=[dict(hca='shca_0',port=1),dict(hca='shca_3',port=1)]
                validate_pair(result.stdout,ports,sender)
                gpu=subprocess.run(args+['--device','0'],capture_output=True,text=True)
                self.assertEqual(gpu.returncode,0,gpu.stderr)
                self.assertEqual(validate_pair(gpu.stdout,ports,sender)['memory'],'device')
            result=subprocess.run(args,env={**os.environ,'CORRUPT':'1'},capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)


if __name__ == '__main__':
    unittest.main()
