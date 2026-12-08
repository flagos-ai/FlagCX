"""Real topology fixtures, symbolic collectives, CPU parser and artifact replay."""
from collections import Counter
from copy import deepcopy
import contextlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / '.github/scripts/ci'), str(ROOT / 'flagcx/tools')]
import unirunner_perf_topology as topology
from unirunner_perf_matrix import make_manifest, command_for
from builders_topology import build_topology, partition
from dsl_validation import validate_host_p2p_progress
from semantics import CollectiveSemantics
from uni_runner import UniRunnerWorkflow
from utils import Collective
import test_unirunner_perf_ci as legacy
measurement_log = legacy.measurement_log

FIXTURES = Path(__file__).parent / 'fixtures/unirunner_topology'


def inventory(devices):
    return dict(devices=[dict(ordinal=i, pci=f'0000:{d+16:02x}:00.0') for i, d in enumerate(devices)])


def ppu_plan(network=False):
    devices = [2, 6, 15, 11, 3, 7, 14, 10] if network else list(range(8))
    weights, _ = topology.ppu_links((FIXTURES/'ppu-topo.txt').read_text(), devices)
    names = ['vsolar_3', 'vsolar_1', 'vsolar_0', 'vsolar_2']
    routes = []
    if network:
        for a in range(8):
            for b in range(8):
                if a//4 != b//4:
                    send, recv = names[a%4], names[b%4]
                    if send == recv: send = names[(a+1)%4]
                    routes.append(dict(src=a, dst=b, send_hca=send, recv_hca=recv,
                                       send_port=1, recv_port=1, send_guid=str(100+int(send[-1])),
                                       recv_guid=str(100+int(recv[-1])), cost=int(names[a%4] != send)))
    return topology.make_plan('ppu', 'simulated-2x4' if network else 'intra', inventory(devices), weights, routes)


def musa_network_plan():
    inv = json.loads((FIXTURES/'musa-inventory.json').read_text())
    weights = topology.musa_links((FIXTURES/'musa-mtlink.log').read_text(), inv)
    routes = []
    for src in range(8):
        for dst in range(8):
            if src//4 != dst//4:
                routes.append(dict(src=src, dst=dst,
                    send_hca=f'mlx5_{src if src < 4 else src+2}',
                    recv_hca=f'mlx5_{dst if dst < 4 else dst+2}',
                    send_port=1, recv_port=1, send_guid=str(src+100), recv_guid=str(dst+100)))
    envelope = topology.make_plan('mthreads', 'simulated-2x4', inv, weights, routes)
    # Exact four rings from failed run 47803945902, independent of planner ties.
    envelope['plan']['rings'] = [[0,1,2,3,4,5,6,7], [0,2,5,7,4,6,1,3],
                                 [0,1,6,4,7,5,2,3], [0,7,6,5,4,3,1,2]]
    envelope['hash'] = str(topology.fingerprint(envelope['plan']))
    return envelope


class TopologyPlanTest(unittest.TestCase):
    def test_ringag_multiring_progress_preserves_net_peers(self):
        envelope = musa_network_plan()
        plan = envelope['plan']
        original = deepcopy(envelope)
        for exponent in range(16, 33):
            with self.subTest(comm_bytes=1 << exponent):
                run = dict(selector=4, comm_bytes=1 << exponent, environment={})
                workflow = build_topology(run, envelope)
                self.assertEqual(envelope, original)
                for rank, dag in workflow.rank_templates().items():
                    self.assertEqual(len(dag.nodes), 29)  # copy + 4 rings * 7 steps
                    p2ps = [n for n in dag.nodes if n.node_type == 'p2p']
                    self.assertTrue(all(n.comm_domain == 0 and len(n.p2p_ops) == 2 for n in p2ps))
                    expected = Counter()
                    for channel, ring in enumerate(plan['rings'], 1):
                        pos = ring.index(rank)
                        expected['send', ring[(pos+1)%8], channel] += 7
                        expected['recv', ring[(pos-1)%8], channel] += 7
                    actual = Counter((op.type, op.peer_rank, op.channel_id)
                                     for n in p2ps for op in n.p2p_ops)
                    self.assertEqual(actual, expected)
                    self.assertTrue(any(plan['nodes'][rank] != plan['nodes'][op.peer_rank]
                                        for n in p2ps for op in n.p2p_ops))
                self.assertEqual(validate_host_p2p_progress(workflow, plan['nodes'])['events'], 464)

    def test_old_split_multiring_is_structurally_valid_but_cannot_progress(self):
        envelope = musa_network_plan()
        original_p2p = UniRunnerWorkflow.p2p
        captured = []

        def split(workflow, rank=None, ops=None, parents=None, **kwargs):
            captured.append(workflow)
            batches = {}
            for op in ops or []:
                domain = int(envelope['plan']['nodes'][rank] != envelope['plan']['nodes'][op.peer_rank])
                batches.setdefault(domain, []).append(op)
            done = [original_p2p(workflow, rank=rank, ops=batch, parents=parents, comm_domain=domain)
                    for domain, batch in batches.items()]
            return done[0] if len(done) == 1 else original_p2p(
                workflow, rank=rank, ops=[], parents=done or parents)

        with patch.object(UniRunnerWorkflow, 'p2p', split):
            build_topology(dict(selector=4, comm_bytes=65536, environment={}), envelope)
        workflow = captured[0]
        self.assertTrue(all(len(dag.nodes) == 57 for dag in workflow.rank_templates().values()))
        workflow.validate_structure()  # Local acyclicity/message pairing misses the defect.
        with self.assertRaisesRegex(ValueError, 'progress cycle'):
            validate_host_p2p_progress(workflow, envelope['plan']['nodes'])
        validate_host_p2p_progress(workflow, envelope['plan']['nodes'], lane_streams=True)

    def test_legacy_mode_and_profile_validation(self):
        for platform in ('ppu','mthreads'):
            config=legacy.UniRunnerPerfMatrixTest().config(platform)
            plan=make_manifest(platform,config,orchestration='legacy')
            self.assertEqual(plan['orchestration'],'legacy')
            self.assertEqual(len(plan['runs']),221)
            self.assertNotIn('topology_profiles',plan['config'])
            self.assertIn('topology_profiles',config)
            self.assertFalse(any('FLAGCX_UNIRUNNER_TOPOLOGY_FILE=' in arg for arg in command_for(plan['runs'][-1],plan,Path('/results'))))
        config=legacy.UniRunnerPerfMatrixTest().config('ppu')
        for broken in (False,[],{'intra':{}}, {'intra':{'broken':None},'simulated-2x4':{}}):
            bad=deepcopy(config);bad['topology_profiles']=broken
            with self.assertRaises(ValueError):make_manifest('ppu',bad)

    def test_actual_p2p_matching_is_independent_of_channel_interleaving(self):
        if not shutil.which('c++'):self.skipTest('C++ compiler required')
        source=(ROOT/'flagcx/core/p2p.cc').read_text()
        actual=source[source.index('static std::map<'):source.index('static inline bool slotIsReusable')]
        preamble='''#include <map>\n#include <mutex>\n#include <cassert>\n#include <cstdint>\n#include <cstddef>\nusing flagcxDataType_t=int;\nconstexpr int FLAGCX_P2P_MAX_OPS=1024;\n'''
        main=r'''
int main(){uint64_t a1,a2,b1,b2,again;size_t slot;
setScopedP2pSlotInfo(0,1,65536,7,0,&a1,&slot,10);
setScopedP2pSlotInfo(0,1,65536,7,0,&a2,&slot,11);
// Receiver posts the other channel first. Each connection still starts at 1.
setScopedP2pSlotInfo(0,1,65536,7,1,&b2,&slot,21);
setScopedP2pSlotInfo(0,1,65536,7,1,&b1,&slot,20);
assert(a1==b1 && a2==b2);
setScopedP2pSlotInfo(0,1,65536,7,0,&again,&slot,10);assert(again!=a1);
releaseP2pSlotInfo(10);
setScopedP2pSlotInfo(0,1,65536,7,0,&again,&slot,10);assert(again==a1);
}'''
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'matching.cc').write_text(preamble+actual+main)
            compiled=subprocess.run(['c++','-std=c++17',str(root/'matching.cc'),'-o',str(root/'matching')],capture_output=True,text=True)
            self.assertEqual(compiled.returncode,0,compiled.stderr)
            self.assertEqual(subprocess.run([str(root/'matching')]).returncode,0)

    def test_actual_ring_initializer_and_nic_selector_consume_plan(self):
        include=Path(os.environ.get('FLAGCX_TEST_JSON_INCLUDE',ROOT/'third-party/json/single_include'))
        if not shutil.which('c++') or not (include/'nlohmann/json.hpp').is_file():
            self.skipTest('C++ compiler and nlohmann include directory required')
        source=(ROOT/'flagcx/core/init.cc').read_text()
        initializer=source[source.index('static flagcxResult_t initCollectiveRingState'):source.index('static flagcxResult_t initTransportsRank')]
        source=(ROOT/'flagcx/core/transport.cc').read_text()
        selector=source[source.index('static flagcxResult_t topologyNetDevice'):source.index('flagcxResult_t\nflagcxNetFinalizePxnSendRoute')]
        stubs=r'''
#include "unirunner_topology.h"
#include <cassert>
#include <cstdlib>
#include <cstring>
enum flagcxResult_t {flagcxSuccess,flagcxInvalidArgument,flagcxNotSupported,flagcxInternalError};
constexpr int MAXCHANNELS=16,FLAGCX_PROTO_SIMPLE=0,FLAGCX_ALGO_RING=0,FLAGCX_SIMPLE_THREAD_THRESHOLD=64,FLAGCX_PTR_CUDA=2;
#define FLAGCXCHECK(x) do{auto result=(x);if(result!=flagcxSuccess)return result;}while(0)
#define INFO(...) do{}while(0)
#define WARN(...) do{}while(0)
const char*flagcxGetEnv(const char*k){return std::getenv(k);}
template<class T>flagcxResult_t flagcxCalloc(T**p,size_t n){*p=(T*)std::calloc(n,sizeof(T));return flagcxSuccess;}
struct flagcxNetProperties_t {const char*name;int port,ptrSupport;uint64_t guid;};
std::vector<flagcxNetProperties_t> properties;
flagcxResult_t devices(int*n){*n=properties.size();return flagcxSuccess;}
flagcxResult_t getProperties(int n,flagcxNetProperties_t*p){*p=properties.at(n);return flagcxSuccess;}
struct Net {decltype(&::devices)devices;decltype(&::getProperties)getProperties;} net{devices,getProperties};
struct flagcxRing {int*userRanks=nullptr;int index,prev,next;};
struct Peer {uint64_t busId,hostHash;};
struct Comm {int nRanks=8,rank=0,nChannels=0,collChannels=0;Peer*peerInfo=nullptr;
flagcxUniRunnerTopology*uniRunnerTopology=nullptr;int buffSizes[1];int threadThresholds[1][1],maxThreads[1][1];
struct {flagcxRing ring;}channels[MAXCHANNELS];Net*netAdaptor=&net;};
using flagcxHeteroComm_t=Comm*;
void cleanup(Comm&c){for(auto&ch:c.channels)std::free(ch.ring.userRanks);delete c.uniRunnerTopology;}
'''
        main=r'''
int main(int argc,char**argv){
setenv("FLAGCX_UNIRUNNER_TOPOLOGY_FILE",argv[1],1);
std::ifstream f(argv[1]);nlohmann::json j;f>>j;auto plan=flagcxUniRunnerTopology::parse(j);
Peer peers[8];for(int r=0;r<8;++r)peers[r]={plan.buses[r],uint64_t(plan.nodes[r]+100)};
for(int rank=0;rank<8;++rank){Comm c;c.rank=rank;c.peerInfo=peers;
assert(initCollectiveRingState(&c)==flagcxSuccess);
for(int channel=0;channel<MAXCHANNELS;++channel){auto expected=plan.rings[(channel/2)%plan.rings.size()];
if(channel%2)std::reverse(expected.begin(),expected.end());auto&ring=c.channels[channel].ring;
for(int i=0;i<8;++i)assert(ring.userRanks[i]==expected[i]);
assert(ring.userRanks[ring.index]==rank);assert(ring.next==expected[(ring.index+1)%8]);}
cleanup(c);}
Comm bad;bad.peerInfo=peers;peers[0].busId^=1;
assert(initCollectiveRingState(&bad)==flagcxInvalidArgument);peers[0].busId^=1;
Comm c;c.peerInfo=peers;assert(initCollectiveRingState(&c)==flagcxSuccess);
for(auto&edge:c.uniRunnerTopology->routes){
properties={{edge.sendHca.c_str(),edge.sendPort,FLAGCX_PTR_CUDA,edge.sendGuid},
{edge.recvHca.c_str(),edge.recvPort,FLAGCX_PTR_CUDA,edge.recvGuid}};
int dev=-1;assert(topologyNetDevice(&c,edge.src,edge.dst,true,&dev)==flagcxSuccess && dev==0);
assert(topologyNetDevice(&c,edge.src,edge.dst,false,&dev)==flagcxSuccess && dev==1);
properties[0].guid^=1;assert(topologyNetDevice(&c,edge.src,edge.dst,true,&dev)==flagcxNotSupported);
}cleanup(c);
}'''
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'binding.cc').write_text(stubs+initializer+selector+main)
            compiled=subprocess.run(['c++','-std=c++17','-I',str(include),'-I',str(ROOT/'flagcx/core/include'),str(root/'binding.cc'),'-o',str(root/'binding')],capture_output=True,text=True)
            self.assertEqual(compiled.returncode,0,compiled.stderr)
            for network in (False,True):
                (root/'plan.json').write_text(json.dumps(ppu_plan(network)))
                result=subprocess.run([str(root/'binding'),str(root/'plan.json')],capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stderr)

    def test_profile_preflight_execution_and_movable_artifacts(self):
        from run_unirunner_perf import execute
        from check_unirunner_perf_results import summarize
        config = legacy.UniRunnerPerfMatrixTest().config('ppu')
        manifest = make_manifest('ppu', config, 'smoke')
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp);output=root/'results';output.mkdir();sysroot=root/'sys'
            near={0:3,1:3,2:3,3:3,4:1,5:1,6:1,7:1,8:2,9:2,10:2,11:2,12:0,13:0,14:0,15:0}
            for gpu,nic in near.items():
                pci=inventory([gpu])['devices'][0]['pci']
                branch=sysroot/'devices'/f'pci0000:{nic:02x}'
                target=branch/pci;target.mkdir(parents=True,exist_ok=True)
                link=sysroot/'bus/pci/devices'/pci;link.parent.mkdir(parents=True,exist_ok=True);link.symlink_to(target)
            for nic in range(4):
                device=sysroot/'devices'/f'pci0000:{nic:02x}'/f'0000:{nic+64:02x}:00.0';device.mkdir()
                hca=sysroot/'class/infiniband'/f'vsolar_{nic}';hca.mkdir(parents=True)
                (hca/'device').symlink_to(device)
                port=hca/'ports/1';port.mkdir(parents=True)
                (port/'state').write_text('4: ACTIVE\n');(port/'link_layer').write_text('InfiniBand\n')
            probes=[]
            def preflight(command,**kwargs):
                if command[:3]==['ppu-smi','topo','-m']:
                    return subprocess.CompletedProcess(command,0,(FIXTURES/'ppu-topo.txt').read_text(),'')
                if command[0].endswith('/perf_topology'):
                    ids=list(map(int,kwargs['env']['CUDA_VISIBLE_DEVICES'].split(',')))
                    return subprocess.CompletedProcess(command,0,'FLAGCX_PERF_DEVICES '+json.dumps(inventory(ids))+'\n','')
                hcas=[command[i+1] for i,v in enumerate(command) if v=='--hca']
                ports=[int(command[i+1]) for i,v in enumerate(command) if v=='--port']
                devices=[int(command[i+1]) for i,v in enumerate(command) if v=='--device']
                ids=[list(map(int,v.split('=',1)[1].split(','))) for v in command if v.startswith('CUDA_VISIBLE_DEVICES=')]
                sender=int(command[command.index('--sender')+1]);src,dst=sender,1-sender
                self.assertNotEqual(hcas[0],hcas[1])
                if ids[0] == [2,3,10,11]:
                    for node in (0,1):
                        self.assertEqual(hcas[node], f'vsolar_{near[ids[node][devices[node]]]}')
                evidence=dict(sender=sender,send_hca=hcas[src],recv_hca=hcas[dst],send_port=ports[src],recv_port=ports[dst],
                    send_guid=str(100+int(hcas[src][-1])),recv_guid=str(100+int(hcas[dst][-1])),bytes=65536,verified=True,memory='device',
                    send_gpu_pci=inventory([ids[src][devices[src]]])['devices'][0]['pci'],
                    recv_gpu_pci=inventory([ids[dst][devices[dst]]])['devices'][0]['pci'])
                probes.append(evidence)
                kwargs['stdout'].write('FLAGCX_PERF_NET_PAIR '+json.dumps(evidence)+'\n')
                return subprocess.CompletedProcess(command,0)
            prepared=topology.prepare_profiles(manifest,output,preflight,sysroot)
            self.assertEqual(len(probes),64)
            self.assertEqual(len(prepared['config']['profile_configs']),4)
            direct = prepared['config']['profile_configs']['simulated-2x4/network-direct']
            self.assertEqual(direct['devices'], [2,3,10,11,6,7,14,15])
            self.assertEqual([{p['hca'] for p in n['hcas']} for n in direct['resolved_network_binding']['nodes']],
                             [{'vsolar_2','vsolar_3'}, {'vsolar_0','vsolar_1'}])
            topology.validate_direct_routes(direct['topology_plan'], direct['network_binding']['node_hcas'])
            # A failed near-NIC probe must not fall back to a remote NIC or
            # silently leave a hole in P2pAG's complete transfer graph.
            only_direct = make_manifest('ppu', config, 'smoke', 'simulated-2x4')
            only_direct['runs'] = [r for r in only_direct['runs'] if r['device_profile'] == 'network-direct']
            failed_probes = []
            def fail_gdr(command, **kwargs):
                if '--device' in command:
                    failed_probes.append(command)
                    return subprocess.CompletedProcess(command, 1)
                return preflight(command, **kwargs)
            failed = root/'failed-direct';failed.mkdir()
            with self.assertRaisesRegex(ValueError, 'No GPU/GDR route'):
                topology.prepare_profiles(only_direct, failed, fail_gdr, sysroot)
            self.assertEqual(len(failed_probes), 1)
            self.assertFalse((failed/'topology/simulated-2x4/network-direct/plan.json').exists())
            runs={r['case_id']:r for r in prepared['runs']}
            def invoke(command,**kwargs):
                run=runs[Path(kwargs['stdout'].name).parent.name]
                cfg=prepared['config']['profile_configs'][run['topology']+'/'+run['device_profile']]
                text=measurement_log(run)
                pcis=inventory(run['devices'])['devices']
                text=re.sub(r'(FLAGCX_PERF_RANK rank=(\d+) pci=)\S+',lambda m:m[1]+pcis[int(m[2])]['pci'],text)
                if run['runner']=='uni':
                    self.assertIn('FLAGCX_UNIRUNNER_TOPOLOGY_FILE='+str((output/cfg['topology_file']).resolve()),command)
                    if run['selector'] in (4,6,7):
                        self.assertEqual(len(list((Path(kwargs['stdout'].name).parent/'topology-dag').glob('*.json'))),8)
                    if 'FLAGCX_PERF_INFO_DIAGNOSTIC=1' in command:
                        text+='\n'.join(f"UniRunner topology rank={r} hash={cfg['topology_hash']} rings={len(cfg['topology_plan']['rings'])}" for r in range(8))+'\n'
                        edges={(e['src'],e['dst']):e for e in cfg['topology_plan']['routes']}
                        if run['selector'] in (4,6,7):
                            workflow=topology.expected_dag(run,dict(plan=cfg['topology_plan'],hash=cfg['topology_hash']))
                            connections={(rank,op.peer_rank,op.type,op.channel_id) for rank,dag in workflow.rank_templates().items()
                                for node in dag.nodes for op in node.p2p_ops if (rank,op.peer_rank) in edges}
                        else:
                            connections={(e['src'],e['dst'],'send',1) for e in edges.values()}|{(e['dst'],e['src'],'recv',1) for e in edges.values()}
                        for rank,peer,direction,channel in sorted(connections):
                            edge=edges[rank,peer] if direction=='send' else edges[peer,rank]
                            text+=f"FLAGCX_PERF_NIC rank={rank} peer={peer} scope=connector direction={direction} channel={channel} hca={edge[direction+'_hca']} port={edge[direction+'_port']} guid={edge[direction+'_guid']}\n"
                if run['device_profile'] == 'network-direct':
                    split = command.index(':')
                    for node, context in enumerate((command[:split], command[split+1:])):
                        pool = cfg['network_binding']['node_hcas'][node]
                        self.assertIn('ACCL_USE_NICS=' + ','.join(pool), context)
                        self.assertIn('FLAGCX_IB_HCA==' + ','.join(pool), context)
                kwargs['stdout'].write(text)
                return subprocess.CompletedProcess(command,0)
            self.assertEqual(execute(prepared,output,invoke),0)
            records=[json.loads(s) for s in (output/'results.jsonl').read_text().splitlines()]
            moved=root/'moved';shutil.copytree(output,moved)
            self.assertEqual(summarize(prepared,records,root/'recheck',artifact_root=moved),[])
            # A successful moved artifact must retain all direct edges. A raw
            # GDR record cannot be deleted just because other algorithms pass.
            pairs_file = moved/'topology/simulated-2x4/network-direct/gdr-pairs.json'
            pairs = pairs_file.read_text()
            data = json.loads(pairs)
            self.assertEqual(len(data), 32)
            pairs_file.write_text(json.dumps(data[:-1]))
            self.assertTrue(any('lacks successful GPU/GDR' in e for e in
                                summarize(prepared,records,root/'missing-direct',artifact_root=moved)))
            pairs_file.write_text(pairs)
            network=next(r for r in records if r['runner']=='uni' and r['topology']=='simulated-2x4')
            log=moved/network['info_diagnostic']['log']
            log.write_text(log.read_text().replace('hca=vsolar_','hca=wrong_'))
            self.assertTrue(any('Actual NET connector' in e for e in summarize(prepared,records,root/'bad',artifact_root=moved)))

    def test_ppu_primary_ring_and_shared_port_boundaries(self):
        plan = ppu_plan()['plan']
        ring = plan['rings'][0]
        self.assertTrue(all(plan['links'][a][b] == 2 for a,b in zip(ring,ring[1:]+ring[:1])))
        for ring in plan['rings']:
            self.assertTrue(all(plan['links'][a][b] > 0 for a,b in zip(ring,ring[1:]+ring[:1])))
        network = ppu_plan(True)['plan']
        route_map = {(e['src'],e['dst']):e for e in network['routes']}
        ports = set()
        for ring in network['rings']:
            cross = [(a,b) for a,b in zip(ring,ring[1:]+ring[:1]) if a//4 != b//4]
            self.assertEqual(len(cross),2)
            for edge in cross:
                route=route_map[edge]
                self.assertNotEqual(route['send_hca'],route['recv_hca'])
                ports.update([route['send_hca'],route['recv_hca']])
        self.assertEqual(ports,{'vsolar_0','vsolar_1','vsolar_2','vsolar_3'})
        for r,p in enumerate(network['lane_peers']):
            self.assertEqual(network['lane_peers'][p],r)
            self.assertEqual(route_map[r,p]['send_hca'],['vsolar_3','vsolar_1','vsolar_0','vsolar_2'][r%4])

    def test_musa_uses_all_neighbors_and_rejects_missing_evidence(self):
        inv=json.loads((FIXTURES/'musa-inventory.json').read_text())
        text=(FIXTURES/'musa-mtlink.log').read_text()
        weights=topology.musa_links(text,inv)
        self.assertTrue(all(weights[a][b]>0 for a in range(8) for b in range(8) if a!=b))
        plan=topology.make_plan('mthreads','intra',inv,weights,[])['plan']
        neighbors=[set() for _ in range(8)]
        for ring in plan['rings']:
            for a,b in zip(ring,ring[1:]+ring[:1]):neighbors[a].add(b);neighbors[b].add(a)
        self.assertTrue(all(len(n)==7 for n in neighbors))
        with self.assertRaisesRegex(ValueError,'complete fast-link ring'):
            topology.make_plan('mthreads','intra',inv,topology.musa_links('',inv),[])

    def test_ppu_direct_profile_has_no_sys(self):
        _,paths=topology.ppu_links((FIXTURES/'ppu-topo.txt').read_text(),[0,1,2,3,8,9,10,11])
        self.assertFalse(any(p=='SYS' for row in paths for p in row))

    def test_ppu_network_direct_topology_and_complete_near_routes(self):
        devices = [2,3,10,11,6,7,14,15]
        weights, paths = topology.ppu_links((FIXTURES/'ppu-topo.txt').read_text(), devices)
        pools = [['vsolar_2','vsolar_3'], ['vsolar_0','vsolar_1']]
        names = ['vsolar_3','vsolar_3','vsolar_2','vsolar_2',
                 'vsolar_1','vsolar_1','vsolar_0','vsolar_0']
        routes = [dict(src=a, dst=b, send_hca=names[a], recv_hca=names[b],
                       send_port=1, recv_port=1, send_guid=str(int(names[a][-1])+100),
                       recv_guid=str(int(names[b][-1])+100))
                  for a in range(8) for b in range(8) if a//4 != b//4]
        plan = topology.make_plan('ppu','simulated-2x4',inventory(devices),weights,routes)['plan']
        plan['near_hcas'] = [dict(hca=hca,port=1) for hca in names]
        topology.validate_direct_routes(plan,pools)
        for group in (list(range(4)), list(range(4,8))):
            self.assertTrue(all(weights[a][b] == 1 for a,b in zip(group,group[1:]+group[:1])))
            self.assertFalse(any(paths[a][b] == 'SYS' for a in group for b in group))
        for mutate in (lambda p:p['routes'].pop(),
                       lambda p:p['routes'].append(deepcopy(p['routes'][0])),
                       lambda p:p['routes'][0].update(src=False),
                       lambda p:p['routes'][0].update(send_port=True),
                       lambda p:p['routes'][0].update(send_hca='vsolar_2'),
                       lambda p:p['near_hcas'][0].update(hca='vsolar_0')):
            bad = deepcopy(plan);mutate(bad)
            with self.assertRaises(ValueError):
                topology.validate_direct_routes(bad,pools)

    def test_collective_semantics_and_permuted_lane_data(self):
        for network in (False,True):
            plan=ppu_plan(network)
            for selector in (4,6,7):
                for count in ((0,1,17,65) if selector!=7 else (0,8,136,520)):
                    run=dict(selector=selector,comm_bytes=count*4,environment={
                        'FLAGCX_UNIRUNNER_NSLICES':'3','FLAGCX_UNIRUNNER_NREDSLICES':'0',
                        'FLAGCX_UNIRUNNER_REDSLICESIZE':'5'})
                    with self.subTest(network=network,selector=selector,count=count):
                        w=build_topology(run,plan)
                        w.validate_structure()
                        if selector!=4:w.semantic_check().raise_for_error()
                        else:
                            sem=CollectiveSemantics('ring-ag',Collective.Custom,8,count,count)
                            for rank in range(8):
                                for owner in range(8):
                                    off,n=partition(0,count,8,owner)
                                    sem.expect(rank,off,sem.input_data[owner][off:off+n])
                            w.semantic_check(sem).raise_for_error()
                        if selector==7 and network:
                            # Exactly one own contribution per rank crosses nodes.
                            for rank,dag in w.rank_templates().items():
                                sends=[op for node in dag.nodes for op in node.p2p_ops if op.type=='send' and op.peer_rank//4!=rank//4]
                                self.assertEqual(sum(op.count for op in sends),count//8)

    def test_four_gib_ranges_and_topology_cache_identity(self):
        for network in (False,True):
            for selector in (4,6,7):
                plan=ppu_plan(network)
                run=dict(selector=selector,comm_bytes=1<<32,environment={
                    'FLAGCX_UNIRUNNER_NSLICES':'4','FLAGCX_UNIRUNNER_REDSLICESIZE':'1048576'})
                w=build_topology(run,plan)
                w.validate_structure()
                other=deepcopy(plan);other['hash']=str(int(plan['hash'])^123)
                self.assertNotEqual(w.cache_key(0).file_name(),build_topology(run,other).cache_key(0).file_name())

    def test_actual_cpp_parser_rejects_corrupt_and_slow_plans(self):
        include=Path(os.environ.get('FLAGCX_TEST_JSON_INCLUDE',ROOT/'third-party/json/single_include'))
        if not shutil.which('c++') or not (include/'nlohmann/json.hpp').is_file():
            self.skipTest('C++ compiler and nlohmann include directory required')
        code=r'''#include "unirunner_topology.h"
int main(int argc,char**argv){try{std::ifstream f(argv[1]);nlohmann::json j;f>>j;
auto p=flagcxUniRunnerTopology::parse(j);return p.buses.size()==8?0:2;}catch(...){return 1;}}'''
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'parse.cc').write_text(code)
            compiled=subprocess.run(['c++','-std=c++17','-I',str(include),'-I',str(ROOT/'flagcx/core/include'),str(root/'parse.cc'),'-o',str(root/'parse')],capture_output=True,text=True)
            self.assertEqual(compiled.returncode,0,compiled.stderr)
            for network in (False,True):
                valid=ppu_plan(network)
                variants=[(valid,0)]
                for mutation in (
                    lambda p:p['rings'][0].__setitem__(0,p['rings'][0][1]),
                    lambda p:p['links'][0].__setitem__(p['rings'][0][1],0),
                    lambda p:p['groups'][0].append(p['groups'][0][0]),
                    lambda p:p['nodes'].__setitem__(0,True),
                    lambda p:p['lane_peers'].__setitem__(0,p['lane_peers'][1])):
                    bad=deepcopy(valid);mutation(bad['plan']);bad['hash']=str(topology.fingerprint(bad['plan']));variants.append((bad,1))
                bad=deepcopy(valid);bad['hash']='1';variants.append((bad,1))
                for plan,expected in variants:
                    (root/'plan.json').write_text(json.dumps(plan))
                    self.assertEqual(subprocess.run([str(root/'parse'),str(root/'plan.json')]).returncode,expected)


if __name__=='__main__':unittest.main()
