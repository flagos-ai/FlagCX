"""Exercise real NET v8 forwarding and native rail preflight/offline contracts."""
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'.github/scripts/ci'))
from unirunner_perf_matrix import make_manifest, command_for, launch_environment, validate_config
from unirunner_perf_network import resolve_bindings
from unirunner_perf_routes import verify_routes
from unirunner_perf_native_rails import (derive_rails, prepare_native_rails, single_rail_manifests,
                                        channel_report, validate_channels, validate_native_artifacts)
from run_unirunner_perf import verify_native_network, execute
from check_unirunner_perf_results import validate_measurement
from test_unirunner_perf_network import fixture
from test_unirunner_perf_routes import evidence
from test_unirunner_perf_ci import measurement_log

RAILS = [[dict(hca='shca_0', port=1, guid='100'), dict(hca='shca_1', port=1, guid='101')],
         [dict(hca='shca_3', port=1, guid='103'), dict(hca='shca_2', port=1, guid='102')]]


def native_log(rails=RAILS, wrapper=True):
    lines = ['NCCL INFO Using network '+('FlagCX_SHCA_Rails_v8' if wrapper else 'IBext_v8')]
    for rank in range(8):
        for dev, p in enumerate(rails[rank//4]):
            if wrapper:
                lines.append('FLAGCX_NATIVE_RAIL '+json.dumps(dict(p, rank=rank, node=rank//4,
                             logical=dev, vendor_dev=dev, pci=f'/sys/devices/pci0000:{dev:02x}')))
        if not wrapper:
            values = ' '.join(f"[{i}]{p['hca']}:{p['port']}/IB" for i,p in enumerate(rails[rank//4]))
            lines.append(f'flagcx-perf-node{rank//4}:10:10 [0] NCCL INFO NET/IB : Using {values} ; OOB ib0:host')
    for dev in range(len(rails[0])):
        for src, dst in [(3,4), (7,0)]:
            for direction, rank in [('send',src), ('receive',dst)]:
                lines.append(f'flagcx-perf-node{rank//4}:10:10 [0] NCCL INFO Channel {dev}/0 : '
                             f'{src}[77000] -> {dst}[85000] [{direction}] via NET/IBext_v8/{dev}/GDRDMA')
    return '\n'.join(lines)+'\n'


class NativeRailTest(unittest.TestCase):
    def plan(self, root):
        config = yaml.safe_load((ROOT/'.github/configs/hygon.yml').read_text())['unirunner_perf']
        # Rail-only tests; graph capability and end-to-end replay have their
        # own fixtures using the same vendor pipeline with graphs enabled.
        config['network_binding']['align_native_graphs'] = False
        sysroot, inventory, _ = fixture(root, config)
        plan = make_manifest('hygon', resolve_bindings(config, inventory, sysroot), 'smoke', 'simulated-2x4')
        def invoke(command, **kw):
            names = [command[i+1] for i,v in enumerate(command) if v == '--hca']
            ports = [dict(hca=n,port=1) for n in names]
            sender = int(command[command.index('--sender')+1])
            good = set(names) in ({'shca_0','shca_3'}, {'shca_1','shca_2'})
            if good: kw['stdout'].write(evidence(ports, sender))
            return subprocess.CompletedProcess(command, 0 if good else 124)
        plan = verify_routes(plan, root, invoke)
        return plan, inventory

    def test_probe_matching_and_launch_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); plan, _ = self.plan(root)
            pairs = json.loads((root/'network-pairs.json').read_text())
            self.assertEqual(derive_rails(plan['config']['resolved_network_binding']['nodes'], pairs['records']), RAILS)
            def build(command, **kw):
                self.assertIn('hygon_native_rail_plugin.cpp', ' '.join(command))
                return subprocess.CompletedProcess(command, 0)
            mapped = prepare_native_rails(plan, root, '/sdk/librccl-net-shca.so', build)
            self.assertNotIn('native_rails', plan['config'])
            for run in mapped['runs']:
                for diagnostic in (False, True):
                    cmd = command_for(run, mapped, root/run['case_id'], diagnostic=diagnostic)
                    if run['runner'] == 'homo':
                        self.assertEqual(cmd.count('NCCL_NET_PLUGIN=flagcx_rail'), 2)
                        self.assertEqual(cmd.count('NCCL_NET=FlagCX_SHCA_Rails_v8'), 2)
                        self.assertIn('FLAGCX_PERF_SHCA_RAILS=shca_3:1:103,shca_2:1:102',cmd)
                        self.assertIn('LD_LIBRARY_PATH='+str((root/'native-rail-plugin').resolve())+':'+os.environ.get('LD_LIBRARY_PATH',''),cmd)
                    else:
                        self.assertEqual(cmd.count('NCCL_NET_PLUGIN=shca'),2)
                        self.assertFalse(any(v.startswith('FLAGCX_PERF_SHCA_') for v in cmd))
            singles = list(single_rail_manifests(mapped))
            self.assertEqual(len(singles),2)
            for i,single in enumerate(singles):
                run = next(r for r in single['runs'] if r['runner']=='homo')
                cmd = command_for(run,single,root,diagnostic=True)
                self.assertEqual([cmd[j+1] for j,v in enumerate(cmd) if v=='-np'], ['4','4'])
                self.assertIn('NCCL_IB_HCA=='+RAILS[1][i]['hca'],cmd)
                self.assertEqual(cmd.count('NCCL_NET_PLUGIN=shca'),2)
            env = launch_environment(mapped['runs'][0], mapped,
                {'NCCL_NET_PLUGIN':'stale', 'FLAGCX_PERF_SHCA_RAILS':'stale'})
            self.assertNotIn('NCCL_NET_PLUGIN',env)
            self.assertNotIn('FLAGCX_PERF_SHCA_RAILS',env)
            config = deepcopy(plan['config']); config['info_diagnostics']=False
            with self.assertRaisesRegex(ValueError,'alignment'): validate_config('hygon',config)

    def test_actual_endpoints_missing_conflicting_and_reset_identities(self):
        good = native_log()
        self.assertEqual(len(validate_channels(good,RAILS)['channels']),4)
        for bad in [good.replace('"guid": "103"','"guid": "102"'),
                    good.replace('"port": 1','"port": true'),
                    good.replace('"vendor_dev": 1','"vendor_dev": 0'),
                    '\n'.join(x for x in good.splitlines() if '"rank": 7' not in x),
                    '\n'.join(x for x in good.splitlines() if '[receive]' not in x),
                    good.replace('[receive] via NET/IBext_v8/0','[receive] via NET/IBext_v8/1'),
                    good.replace('NET/IBext_v8','NET/Socket'),
                    good+'FLAGCX_NATIVE_RAIL "bad"\n']:
            with self.subTest(bad=bad[-150:]), self.assertRaises(ValueError): validate_channels(bad,RAILS)
        single = [[RAILS[0][0]], [RAILS[1][0]]]
        validate_channels(native_log(single,False),single,wrapper=False)
        with self.assertRaises(ValueError):
            validate_channels(native_log(single,False).replace('shca_3','shca_2'),single,wrapper=False)
        with self.assertRaisesRegex(ValueError,'debug output'):
            validate_measurement({},'FLAGCX_NATIVE_RAIL {}')
        with self.assertRaisesRegex(ValueError,'debug output'):
            validate_measurement({},'FLAGCX_NATIVE_INIT {}')

    def test_timeout_retains_pair_diagnosis_and_offline_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); plan, inventory = self.plan(root)
            plan = prepare_native_rails(plan,root,'/sdk/librccl-net-shca.so',
                                       lambda *a,**kw:subprocess.CompletedProcess(a[0],0))
            algorithm_calls=[]
            def invoke(cmd, **kw):
                settings=dict(v.split('=',1) for v in cmd if v.startswith('FLAGCX_PERF_') and '=' in v)
                selector=int(settings['FLAGCX_PERF_SELECTOR'])
                algorithm_calls.append(selector)
                size=int(cmd[cmd.index('-b')+1])
                run = next(r for r in plan['runs'] if r['runner']==settings['FLAGCX_PERF_RUNNER']
                           and r['selector']==(None if selector==-1 else selector)
                           and r['collective']==settings['FLAGCX_PERF_COLLECTIVE'] and r['comm_bytes']==size)
                text = measurement_log(run)
                for rank in range(8):
                    text=text.replace(f'pci=0000:{rank:02x}:00.0','pci='+inventory['devices'][rank]['pci'])
                before, raw = text.split('FLAGCX_PERF_RESULT ')
                value=json.loads(raw)
                if run['runner']=='homo':
                    value['native_probe'].update(status='UNAVAILABLE', readable=False,reason='missing', counters=[])
                wrapper='NCCL_NET_PLUGIN=flagcx_rail' in cmd
                if wrapper: rails=RAILS
                else:
                    names=[v.split('==',1)[1] for v in cmd if v.startswith('NCCL_IB_HCA==')]
                    rails=([[next(p for p in RAILS[node] if p['hca']==names[node])] for node in range(2)]
                           if run['runner']=='homo' else RAILS)
                info=(native_log(rails,wrapper) if run['runner']=='homo'
                      and settings.get('FLAGCX_PERF_INFO_DIAGNOSTIC')=='1' else '')
                kw['stdout'].write(info+before+'FLAGCX_PERF_RESULT '+json.dumps(value)+'\n')
                return subprocess.CompletedProcess(cmd,0)
            for i,single in enumerate(single_rail_manifests(plan)):
                directory=root/f'native-single-rail-{i}';directory.mkdir()
                verify_native_network(single,directory,invoke)
            verify_native_network(plan,root,invoke)
            self.assertEqual(execute(plan,root,invoke),0)
            self.assertGreater(algorithm_calls.index(7),max(i for i,v in enumerate(algorithm_calls) if v==8))
            qualification=json.loads((root/'groupedag-preflight/diagnostic.json').read_text())
            grouped=json.loads((root/qualification['command']).read_text())
            self.assertEqual(grouped.count('FLAGCX_INTERSERVER_ROUTE_FILE='+str((root/'verified-routes.xml').resolve())),2)
            validate_native_artifacts(plan,root)
            moved=root/'moved';shutil.copytree(root,moved,symlinks=True,ignore=shutil.ignore_patterns('moved'))
            # Offline validation must use moved log paths, not runtime plugin paths.
            for path in list(root.glob('network-preflight-*.log'))+list(root.glob('native-single-rail-*/network-preflight-*.log')):
                path.unlink()
            validate_native_artifacts(plan,moved)
            checked=subprocess.run([sys.executable,str(ROOT/'.github/scripts/ci/check_unirunner_perf_results.py'),
                '--manifest',str(moved/'manifest.json'),'--results',str(moved/'results.jsonl'),
                '--output',str(root/'offline-report')],cwd='/',capture_output=True,text=True)
            self.assertEqual(checked.returncode,0,checked.stdout+checked.stderr)
            (moved/'native-single-rail-0/network-preflight-allreduce.log').write_text('broken')
            with self.assertRaises(ValueError): validate_native_artifacts(plan,moved)
            def timeout(cmd,**kw):
                kw['stdout'].write(native_log().replace('[receive] via NET/IBext_v8/0',
                                                       '[receive] via NET/IBext_v8/1'))
                return subprocess.CompletedProcess(cmd,124)
            with self.assertRaisesRegex(ValueError,'124.*Unreachable'):
                verify_native_network(plan,root,timeout)
            report=json.loads((root/'network-preflight-allreduce.rails.json').read_text())
            self.assertEqual(report['status'],'FAIL')
            self.assertTrue(any('shca_0:1 -> shca_2:1' in e for e in report['errors']))


MOCK = r'''
#include "hygon_native_net_v8.h"
#include <cstdlib>
#include <cstring>
static ncclResult_t init(ncclDebugLogger_t) {return std::getenv("FAIL_INIT")?ncclSystemError:ncclSuccess;}
static ncclResult_t devices(int*n) {*n=2;return ncclSuccess;}
static ncclResult_t properties(int d,ncclNetProperties_v8_t*p) {
 *p={};p->name=(char*)(d?"shca_3":"shca_2");p->pciPath=(char*)(d?"/sys/nic3":"/sys/nic2");
 p->port=1;p->guid=d?103:102;p->ptrSupport=3;p->speed=d?200:100;
 if(std::getenv("DUPLICATE")){p->name=(char*)"shca_3";p->guid=103;}
 return ncclSuccess;
}
static ncclResult_t listen(int d,void*,void**c){*c=(void*)(intptr_t)(d+10);return ncclSuccess;}
static ncclResult_t connect(int d,void*,void**c,ncclNetDeviceHandle_v8_t**){*c=(void*)(intptr_t)(d+20);return ncclSuccess;}
static ncclResult_t accept(void*,void**c,ncclNetDeviceHandle_v8_t**){*c=(void*)31;return ncclSuccess;}
static ncclResult_t reg(void*,void*,size_t,int,void**m){*m=(void*)41;return ncclSuccess;}
static ncclResult_t dereg(void*,void*){return ncclSuccess;}
static ncclResult_t send(void*,void*,int,int,void*,void**r){*r=(void*)51;return ncclSuccess;}
static ncclResult_t recv(void*,int,void**,int*,int*,void**,void**r){*r=(void*)61;return ncclSuccess;}
static ncclResult_t flush(void*,int,void**,int*,void**,void**r){*r=(void*)71;return ncclSuccess;}
static ncclResult_t test(void*,int*done,int*size){*done=1;*size=64;return ncclSuccess;}
static ncclResult_t close(void*){return ncclSuccess;}
extern "C" {ncclNet_v8_t ncclNetPlugin_v8={"IBext_v8",init,devices,properties,listen,connect,
 accept,reg,nullptr,dereg,send,recv,flush,test,close,close,close,nullptr,nullptr};}
'''

HARNESS = r'''
#include "hygon_native_net_v8.h"
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
int main(int argc,char**argv){
 void*lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);assert(lib);
 auto*p=(ncclNet_v8_t*)dlsym(lib,"ncclNetPlugin_v8");assert(p);
 // RCCL's compatibility loader calls init before reading operational callbacks.
 auto initialize=p->init;
 if(std::getenv("BAD")){auto r=initialize(nullptr);assert(r!=ncclSuccess);assert(initialize(nullptr)==r);return 0;}
 assert(initialize(nullptr)==ncclSuccess);
 auto table=*p;
 assert(table.init(nullptr)==ncclSuccess);
 int n=0;assert(table.devices(&n)==ncclSuccess && n==2);
 ncclNetProperties_v8_t props={};assert(table.getProperties(0,&props)==ncclSuccess);
 assert(!strcmp(props.name,"shca_3") && props.guid==103 && props.speed==200 && props.ptrSupport==3);
 assert(!strcmp(props.pciPath,"/sys/nic3"));
 assert(table.getProperties(1,&props)==ncclSuccess && props.guid==102);
 assert(table.getProperties(2,&props)==ncclInvalidArgument);
 void*c=nullptr;assert(table.listen(0,nullptr,&c)==ncclSuccess && c==(void*)11);
 assert(table.connect(1,nullptr,&c,nullptr)==ncclSuccess && c==(void*)20);
 assert(table.accept(nullptr,&c,nullptr)==ncclSuccess && c==(void*)31);
 assert(table.regMrDmaBuf==nullptr && table.getDeviceMr==nullptr && table.irecvConsumed==nullptr);
 assert(table.regMr(nullptr,nullptr,64,1,&c)==ncclSuccess && c==(void*)41);
 assert(table.isend(nullptr,nullptr,64,0,nullptr,&c)==ncclSuccess && c==(void*)51);
 assert(table.irecv(nullptr,0,nullptr,nullptr,nullptr,nullptr,&c)==ncclSuccess && c==(void*)61);
 assert(table.iflush(nullptr,0,nullptr,nullptr,nullptr,&c)==ncclSuccess && c==(void*)71);
 int done=0,size=0;assert(table.test(c,&done,&size)==ncclSuccess && done==1 && size==64);
 assert(table.deregMr(nullptr,c)==ncclSuccess);
 assert(table.closeSend(c)==ncclSuccess && table.closeRecv(c)==ncclSuccess && table.closeListen(c)==ncclSuccess);
 return 0;
}
'''


class RealNativePluginTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which('c++'),'C++ compiler required')
    def test_real_plugin_reorders_all_device_entries_and_forwards_vendor_abi(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);include=ROOT/'test/perf/host_api'
            (root/'mock.cpp').write_text(MOCK);(root/'harness.cpp').write_text(HARNESS)
            lazy=MOCK.replace('static ncclResult_t init(ncclDebugLogger_t) {return std::getenv("FAIL_INIT")?ncclSystemError:ncclSuccess;}',
                              'static ncclResult_t init(ncclDebugLogger_t);')
            lazy=lazy.replace('extern "C" {ncclNet_v8_t ncclNetPlugin_v8={', 'static ncclNet_v8_t fullTable={').replace('nullptr,nullptr};}', 'nullptr,nullptr};')
            lazy+='\nextern "C" {ncclNet_v8_t ncclNetPlugin_v8={"IBext_v8",init};}\nstatic ncclResult_t init(ncclDebugLogger_t) {if(std::getenv("FAIL_INIT"))return ncclSystemError; ncclNetPlugin_v8=fullTable; if(std::getenv("MISSING_CALLBACK"))ncclNetPlugin_v8.iflush=nullptr;return ncclSuccess;}\n'
            (root/'lazy.cpp').write_text(lazy)
            for source,target,flags in [(root/'mock.cpp',root/'vendor.so',['-shared','-fPIC']),
                    (root/'lazy.cpp',root/'lazy.so',['-shared','-fPIC']),
                    (include/'hygon_native_rail_plugin.cpp',root/'adapter.so',['-shared','-fPIC','-pthread']),
                    (root/'harness.cpp',root/'harness',[])]:
                libs=['-ldl'] if sys.platform.startswith('linux') else []
                result=subprocess.run(['c++','-std=c++17','-I',str(include),str(source),*flags,*libs,'-o',str(target)],capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stderr)
            env=dict(os.environ,FLAGCX_PERF_SHCA_VENDOR=str(root/'vendor.so'),
                     FLAGCX_PERF_SHCA_RAILS='shca_3:1:103,shca_2:1:102',
                     OMPI_COMM_WORLD_RANK='4',FLAGCX_HOSTID='flagcx-perf-node1')
            result=subprocess.run([str(root/'harness'),str(root/'adapter.so')],env=env,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr);self.assertNotIn('FLAGCX_NATIVE_RAIL',result.stderr)
            self.assertNotIn('FLAGCX_NATIVE_INIT',result.stderr)
            result=subprocess.run([str(root/'harness'),str(root/'adapter.so')],
                                  env=dict(env,FLAGCX_PERF_INFO_DIAGNOSTIC='1'),capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            lazy_env=dict(env,FLAGCX_PERF_SHCA_VENDOR=str(root/'lazy.so'),FLAGCX_PERF_INFO_DIAGNOSTIC='1')
            result=subprocess.run([str(root/'harness'),str(root/'adapter.so')],env=lazy_env,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            stages=[json.loads(l.split(' ',1)[1]) for l in result.stderr.splitlines() if l.startswith('FLAGCX_NATIVE_INIT ')]
            self.assertLess([r['stage'] for r in stages].index('vendor_init.end'), [r['stage'] for r in stages].index('callbacks'))
            for extra,stage in [({'FAIL_INIT':'1'},'vendor_init.end'),({'MISSING_CALLBACK':'1'},'callbacks')]:
                result=subprocess.run([str(root/'harness'),str(root/'adapter.so')],env=dict(lazy_env,BAD='1',**extra),capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stderr)
                self.assertIn('"stage":"'+stage+'"',result.stderr)
            result=subprocess.run([str(root/'harness'),str(root/'adapter.so')],env=lazy_env,capture_output=True,text=True)
            rows=[json.loads(l.split(' ',1)[1]) for l in result.stderr.splitlines() if l.startswith('FLAGCX_NATIVE_RAIL ')]
            self.assertEqual([(r['logical'],r['vendor_dev'],r['hca'],r['node']) for r in rows],
                             [(0,1,'shca_3',1),(1,0,'shca_2',1)])
            for spec in ['', 'shca_3:1:103', 'shca_3:1:103,shca_3:1:103',
                         'shca_3:1:999,shca_2:1:102', 'shca_3:2:103,shca_2:1:102',
                         'shca_3:1:103,shca_2:1:102,']:
                result=subprocess.run([str(root/'harness'),str(root/'adapter.so')],
                    env=dict(env,BAD='1',FLAGCX_PERF_SHCA_RAILS=spec),capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stderr)
            result=subprocess.run([str(root/'harness'),str(root/'adapter.so')],
                                  env=dict(env,BAD='1',DUPLICATE='1'),capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)


if __name__ == '__main__': unittest.main()
