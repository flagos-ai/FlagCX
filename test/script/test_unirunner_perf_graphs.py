"""Exercise real-graph import gates, endpoint correction and portable replay."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'.github/scripts/ci'))
from unirunner_perf_native_graphs import (canonical, correct_graphs, files, parse_graph,
    prepare_native_graphs, validate_graph_artifacts, validate_loaded)
from unirunner_perf_matrix import command_for, launch_environment, validate_config
from unirunner_perf_native_rails import prepare_native_rails, single_rail_manifests
from run_unirunner_perf import execute, verify_native_network
from check_unirunner_perf_results import validate_measurement
import test_hygon_native_rails as rail_tests
from test_unirunner_perf_ci import measurement_log

RAILS, native_log = rail_tests.RAILS, rail_tests.native_log


def original_graph(node):
    return ET.parse(Path(__file__).parent/'fixtures/hygon_native_graphs'/f'node{node}.xml').getroot()


def receipts():
    return '\n'.join(f'flagcx-perf-node{rank//4}:{100+rank}:10 [0] NCCL INFO '
        f'Search {ident} : 4 channels loaded from XML graph'
        for rank in range(8) for ident in (0, 1))+'\n'


def init_log(plan, graphs, imported=False):
    # Model the bug in the actual channel endpoints, not just graph dumps:
    # the original node1 graphs select the opposite logical rail.
    rows = native_log().splitlines()
    rows = [row for row in rows if 'Channel ' not in row]
    for rank in range(8):
        rows.append('FLAGCX_NATIVE_GRAPH_INIT '+json.dumps(dict(rank=rank,
            node=rank//4, pid=100+rank, ranks=8, local_ranks=4, native=True,
            pci=plan['config']['resolved_network_binding']['nodes'][rank//4]['gpu_pcis'][rank%4])))
    for channel in range(4):
        for src, dst in [(3, 4), (7, 0)]:
            for direction, rank in [('send', src), ('receive', dst)]:
                node = rank//4
                dev = int(graphs[node][0][channel][0].get('dev'), 16)
                rows.append(f'flagcx-perf-node{node}:{100+rank}:10 [0] NCCL INFO '
                    f'Channel {channel}/0 : {src}[77000] -> {dst}[85000] '
                    f'[{direction}] via NET/IBext_v8/{dev}/GDRDMA')
    return '\n'.join(rows)+'\n'+(receipts() if imported else '')


class GraphTest(unittest.TestCase):
    def plan(self, root):
        # Reuse the real reachability matrix and GPU inventory from rail tests.
        with redirect_stdout(io.StringIO()):
            plan, inventory = rail_tests.NativeRailTest().plan(root)
        plan['config']['network_binding']['align_native_graphs'] = True
        plan = prepare_native_rails(plan, root, '/sdk/librccl-net-shca.so',
            lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0))
        return plan, inventory

    def sdk(self, plan, calls, fault=None):
        def invoke(command, **kw):
            split = command.index(':')
            contexts = [command[:split], command[split+1:]]
            settings = [dict(c[i+1].split('=', 1) for i, v in enumerate(c) if v == '-x')
                        for c in contexts]
            phase = Path(settings[0]['NCCL_GRAPH_DUMP_FILE']).parent.name
            calls.append(phase)
            graphs = []
            for node, (context, env) in enumerate(zip(contexts, settings)):
                self.assertEqual(context[context.index('-np')+1], '4')
                self.assertTrue(context[-1].endswith('/perf_native_graph'))
                self.assertNotIn('-b', context)
                self.assertEqual(env['NCCL_GRAPH_DUMP_FILE_RANK'], str(node*4))
                self.assertEqual(env['NCCL_DEBUG'], 'INFO')
                self.assertEqual(env['NCCL_NET'], 'FlagCX_SHCA_Rails_v8')
                self.assertEqual(kw['env']['FLAGCX_CI_TEST_MAX_ATTEMPTS'], '1')
                source = env.get('NCCL_GRAPH_FILE')
                graph = ET.parse(source).getroot() if source else original_graph(node)
                if fault == 'ignored' and phase == 'roundtrip':
                    graph = original_graph(node)
                if fault == 'gpu-order' and phase == 'roundtrip':
                    part = graph[0][0]
                    part[1].attrib, part[2].attrib = part[2].attrib, part[1].attrib
                graphs.append(graph)
                if not (fault == 'unsupported' and phase == 'export'):
                    ET.ElementTree(graph).write(env['NCCL_GRAPH_DUMP_FILE'], encoding='unicode')
            text = init_log(plan, graphs, phase != 'export')
            if fault == 'ignored' and phase == 'roundtrip':
                text = text.replace(' channels loaded from XML graph', ' channels recomputed')
            if fault == 'endpoints' and phase == 'verify':
                text = init_log(plan, [original_graph(n) for n in range(2)], True)
            if fault == 'identity' and phase == 'export':
                text = text.replace('"rank": 7', '"rank": 6')
            kw['stdout'].write(text)
            return subprocess.CompletedProcess(command, 124 if fault == 'timeout' else 0)
        return invoke

    def test_only_node1_net_endpoints_change_and_parser_rejects_bad_graphs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'graph.xml'
            original = [original_graph(n) for n in range(2)]
            corrected = correct_graphs(original, RAILS)
            self.assertEqual(canonical(corrected[0]), canonical(original[0]))
            self.assertNotEqual(canonical(corrected[1]), canonical(original[1]))
            restored = deepcopy(corrected[1])
            for before, after in zip(original[1], restored):
                for left, right in zip(before, after):
                    right[0].attrib, right[-1].attrib = left[0].attrib, left[-1].attrib
            self.assertEqual(canonical(restored), canonical(original[1]))
            ET.ElementTree(original[0]).write(path)
            self.assertEqual(canonical(parse_graph(path, RAILS[0])), canonical(original[0]))
            for fault in ('root', 'count', 'duplicate', 'crossnic', 'encoding', 'bandwidth',
                          'gpu', 'rail', 'active', 'text', 'container'):
                graph = deepcopy(original[0])
                if fault == 'root': graph.set('version', '2')
                if fault == 'count': graph[0].set('nchannels', '5')
                if fault == 'duplicate': graph.append(deepcopy(graph[0]))
                if fault == 'crossnic': graph[0].set('crossnic', '1')
                if fault == 'encoding': graph[0][0][0].set('dev', '100000001')
                if fault == 'bandwidth': graph[0].set('speedintra', 'nan')
                if fault == 'gpu': graph[0][0][1].set('dev', graph[0][0][2].get('dev'))
                if fault == 'rail':
                    for part in graph[0]: part[0].set('dev', '0'); part[-1].set('dev', '0')
                if fault == 'active': graph[0].set('id', '3')
                if fault == 'text': graph[0].text = 'unexpected'
                if fault == 'container': ET.SubElement(graph[0][0][0], 'gpu', dev='0')
                ET.ElementTree(graph).write(path)
                with self.subTest(fault=fault), self.assertRaises(ValueError):
                    parse_graph(path, RAILS[0])
            path.write_text('<graphs>')
            with self.assertRaises(ValueError): parse_graph(path, RAILS[0])

    def test_real_graph_pipeline_replay_after_move_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)/'source'; root.mkdir()
            plan, _ = self.plan(root)
            calls = []
            result = prepare_native_graphs(plan, root, self.sdk(plan, calls))
            self.assertEqual(calls, ['export', 'roundtrip', 'verify'])
            self.assertNotIn('native_graph_files', plan['config'])
            self.assertEqual(result['config']['native_graph_files'], files('corrected'))
            for phase in ('export', 'roundtrip', 'corrected', 'verify'):
                for node, name in enumerate(files(phase)):
                    saved = ET.parse(root/name).getroot()
                    self.assertEqual([canonical(g) for g in saved if not len(g)],
                                     [canonical(g) for g in original_graph(node) if not len(g)])
            validate_graph_artifacts(result, root)
            moved = Path(tmp)/'moved'; shutil.move(root, moved)
            validate_graph_artifacts(result, moved)
            path = moved/files('corrected')[1]; good = path.read_text()
            path.write_text(good.replace('speedintra="24"', 'speedintra="23"'))
            with self.assertRaisesRegex(ValueError, 'unapproved NET'):
                validate_graph_artifacts(result, moved)
            path.write_text(good)
            (moved/'native-graphs/verify/result.json').write_text('{"status":"PASS","exit_code":false}')
            with self.assertRaisesRegex(ValueError, 'did not complete'):
                validate_graph_artifacts(result, moved)

    def test_real_sdk_inactive_graphs_can_share_an_id_with_distinct_patterns(self):
        with tempfile.TemporaryDirectory() as tmp:
            for node in range(2):
                original = original_graph(node)
                path = Path(tmp)/f'node{node}.xml'
                ET.ElementTree(original).write(path)
                parsed = parse_graph(path, RAILS[node])
                self.assertEqual(canonical(parsed), canonical(original))
                self.assertEqual([(g.get('id'), g.get('pattern'), g.get('nchannels'))
                                  for g in parsed if not len(g)],
                                 [('2', '6', '0'), ('2', '3', '0'), ('3', '5', '0')])

    def test_duplicate_active_or_inactive_identities_and_damaged_empty_graphs_fail(self):
        faults = ('active_duplicate', 'inactive_duplicate', 'inactive_conflict',
                  'inactive_missing_pattern', 'inactive_bad_pattern', 'inactive_child',
                  'inactive_missing_child', 'inactive_negative_count',
                  'inactive_after_active', 'inactive_before_active')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'graph.xml'
            for fault in faults:
                graph = original_graph(0)
                inactive = graph[2]
                if fault == 'active_duplicate':
                    other = deepcopy(graph[0]); other.set('pattern', '1'); graph.append(other)
                if fault in ('inactive_duplicate', 'inactive_conflict'):
                    other = deepcopy(inactive)
                    if fault == 'inactive_conflict': other.set('speedinter', '1')
                    graph.append(other)
                if fault == 'inactive_missing_pattern': inactive.attrib.pop('pattern')
                if fault == 'inactive_bad_pattern': inactive.set('pattern', 'invalid')
                if fault == 'inactive_child': ET.SubElement(inactive, 'channel')
                if fault == 'inactive_missing_child': inactive.set('nchannels', '1')
                if fault == 'inactive_negative_count': inactive.set('nchannels', '-1')
                if fault.startswith('inactive_') and fault.endswith('_active'):
                    other = deepcopy(inactive); other.set('id', '0')
                    if fault == 'inactive_before_active': graph.insert(0, other)
                    else: graph.append(other)
                ET.ElementTree(graph).write(path)
                with self.subTest(fault=fault), self.assertRaises(ValueError):
                    parse_graph(path, RAILS[0])

    def test_unsupported_ignored_and_wrong_actual_endpoints_stop_before_gpu_work(self):
        for fault, phases in [('unsupported', 1), ('timeout', 1), ('identity', 1),
                              ('ignored', 2), ('gpu-order', 2), ('endpoints', 3)]:
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
                root = Path(tmp); plan, _ = self.plan(root); calls = []
                with self.assertRaisesRegex(ValueError, 'Native RCCL graph preparation failed'):
                    prepare_native_graphs(plan, root, self.sdk(plan, calls, fault))
                self.assertEqual(len(calls), phases)
                meta = json.loads((root/'native-graphs/manifest.json').read_text())
                self.assertEqual(meta['status'], 'FAIL')
                self.assertEqual(meta['phase'], calls[-1])
                self.assertNotIn('native_graph_files', plan['config'])
                self.assertTrue((root/f'native-graphs/{calls[-1]}/rails.json').is_file())

    def test_graph_variables_are_scoped_and_receipts_require_all_ranks(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp); plan, _ = self.plan(root)
            result = prepare_native_graphs(plan, root, self.sdk(plan, []))
            for run in result['runs']:
                for bootstrap in (False, True):
                    cmd = command_for(run, result, root/run['case_id'], bootstrap=bootstrap)
                    paths = [v for v in cmd if v.startswith('NCCL_GRAPH_FILE=')]
                    self.assertEqual(len(paths), 2 if run['runner'] == 'homo' and not bootstrap else 0)
                    self.assertFalse(any(v.startswith('NCCL_GRAPH_DUMP_FILE=') for v in cmd))
            for single in single_rail_manifests(result):
                self.assertFalse(single['config']['network_binding']['align_native_graphs'])
                cmd = command_for(single['runs'][0], single, root)
                self.assertFalse(any(v.startswith('NCCL_GRAPH_') for v in cmd))
            env = launch_environment(result['runs'][0], result, dict(NCCL_GRAPH_FILE='stale',
                NCCL_GRAPH_DUMP_FILE='stale', NCCL_GRAPH_DUMP_FILE_RANK='7'))
            self.assertFalse(any(k.startswith('NCCL_GRAPH_') for k in env))
            config = deepcopy(result['config']); config['environment']['NCCL_GRAPH_FILE'] = '/stale'
            with self.assertRaisesRegex(ValueError, 'managed'): validate_config('hygon', config)
            graphs = [original_graph(n) for n in range(2)]
            validate_loaded(receipts(), graphs)
            for bad in [receipts().replace('node1:107:', 'node1:106:'),
                        receipts().replace('Search 1 : 4', 'Search 1 : 0')]:
                with self.assertRaises(ValueError): validate_loaded(bad, graphs)
            with self.assertRaisesRegex(ValueError, 'debug output'):
                validate_measurement({}, 'FLAGCX_NATIVE_GRAPH_INIT {}')

    def test_execution_and_standalone_checker_replay_graph_imports(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)/'source'; root.mkdir(); plan, inventory = self.plan(root)
            plan = prepare_native_graphs(plan, root, self.sdk(plan, []))
            def invoke(command, **kw):
                settings = dict(v.split('=', 1) for v in command if v.startswith('FLAGCX_PERF_') and '=' in v)
                selector = int(settings['FLAGCX_PERF_SELECTOR'])
                size = int(command[command.index('-b')+1])
                run = next(r for r in plan['runs'] if r['runner'] == settings['FLAGCX_PERF_RUNNER']
                    and r['selector'] == (None if selector == -1 else selector)
                    and r['collective'] == settings['FLAGCX_PERF_COLLECTIVE'] and r['comm_bytes'] == size)
                text = measurement_log(run)
                for rank in range(8):
                    text = text.replace(f'pci=0000:{rank:02x}:00.0', 'pci='+inventory['devices'][rank]['pci'])
                before, raw = text.split('FLAGCX_PERF_RESULT '); value = json.loads(raw)
                if run['runner'] == 'homo':
                    value['native_probe'].update(status='UNAVAILABLE', readable=False, reason='missing', counters=[])
                info = ''
                if run['runner'] == 'homo' and settings.get('FLAGCX_PERF_INFO_DIAGNOSTIC') == '1':
                    if 'NCCL_NET_PLUGIN=flagcx_rail' in command:
                        info = native_log()+receipts()
                    else:
                        names = [v.split('==', 1)[1] for v in command if v.startswith('NCCL_IB_HCA==')]
                        rails = [[next(p for p in RAILS[n] if p['hca'] == names[n])] for n in range(2)]
                        info = native_log(rails, False)
                kw['stdout'].write(info+before+'FLAGCX_PERF_RESULT '+json.dumps(value)+'\n')
                return subprocess.CompletedProcess(command, 0)
            for i, single in enumerate(single_rail_manifests(plan)):
                directory = root/f'native-single-rail-{i}'; directory.mkdir()
                verify_native_network(single, directory, invoke)
            verify_native_network(plan, root, invoke)
            self.assertEqual(execute(plan, root, invoke), 0)
            moved = Path(tmp)/'moved'; shutil.move(root, moved)
            def check():
                return subprocess.run([sys.executable, str(ROOT/'.github/scripts/ci/check_unirunner_perf_results.py'),
                    '--manifest', str(moved/'manifest.json'), '--results', str(moved/'results.jsonl'),
                    '--output', str(Path(tmp)/'offline')], cwd='/', capture_output=True, text=True)
            checked = check()
            self.assertEqual(checked.returncode, 0, checked.stdout+checked.stderr)
            diagnostic = next(moved.glob('simulated-2x4-homo-*/diagnostic.log'))
            diagnostic.write_text(diagnostic.read_text().replace(' channels loaded from XML graph', ' recomputed'))
            checked = check()
            self.assertNotEqual(checked.returncode, 0)
            self.assertIn('import not confirmed', checked.stdout+checked.stderr)


PROBE_MPI = r'''
#pragma once
#include <cstdlib>
#define MPI_SUCCESS 0
#define MPI_COMM_WORLD 0
#define MPI_INT 0
#define MPI_MIN 0
#define MPI_BYTE 0
#define MPI_IN_PLACE nullptr
inline int MPI_Init(int*, char***) {return 0;}
inline int MPI_Comm_rank(int, int* rank) {*rank=atoi(getenv("TEST_RANK"));return 0;}
inline int MPI_Comm_size(int, int* size) {*size=8;return 0;}
inline int MPI_Allreduce(void*, void*, int, int, int, int) {return 0;}
inline int MPI_Bcast(void*, int, int, int, int) {return 0;}
inline int MPI_Abort(int, int code) {std::exit(code);}
inline int MPI_Finalize() {return 0;}
'''

PROBE_ADAPTOR = r'''
#pragma once
#include "flagcx.h"
#include <cstdio>
#include <cstdlib>
struct TestAdaptor {
  flagcxResult_t getDevicePciBusId(char* pci, int size, int dev) {
    snprintf(pci,size,"0000:%02x:00.0",dev+atoi(getenv("TEST_RANK"))/4*4);
    return flagcxSuccess;
  }
};
static TestAdaptor storage;
static TestAdaptor* deviceAdaptor=&storage;
'''

PROBE_COMM = r'''
#pragma once
#include "flagcx.h"
enum {flagcxCommunicatorHomo=1};
struct flagcxComm {int commType, homoRanks, localRanks;};
'''

PROBE_API = r'''
#include "flagcx.h"
#include "global_comm.h"
#include <cstdlib>
static flagcxDeviceHandle handle={};
static flagcxComm communicator={};
static int selected=-1;
static flagcxResult_t count(int* n) {*n=getenv("BAD_COUNT")?8:4;return flagcxSuccess;}
static flagcxResult_t set(int dev) {selected=dev;return flagcxSuccess;}
extern "C" {
flagcxResult_t flagcxDeviceHandleInit(flagcxDeviceHandle_t* out) {
  handle.getDeviceCount=count;handle.setDevice=set;*out=&handle;return flagcxSuccess;
}
flagcxResult_t flagcxDeviceHandleFree(flagcxDeviceHandle_t h) {
  return h==&handle?flagcxSuccess:flagcxInvalidArgument;
}
flagcxResult_t flagcxGetUniqueId(flagcxUniqueId_t) {return flagcxSuccess;}
flagcxResult_t flagcxCommInitRank(flagcxComm_t* out,int n,flagcxUniqueId_t,int rank) {
  if(n!=8 || selected!=rank%4)return flagcxInvalidArgument;
  communicator={getenv("BAD_MODE")?0:flagcxCommunicatorHomo,8,4};
  *out=&communicator;return flagcxSuccess;
}
flagcxResult_t flagcxCommDestroy(flagcxComm_t c) {
  return c==&communicator?flagcxSuccess:flagcxInvalidArgument;
}
}
// Deliberately no GPU collective, allocation, stream or kernel definitions:
// accidental use in the init-only probe must fail linking.
'''


class RealGraphProbeTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which('c++'), 'C++ compiler required')
    def test_actual_helper_uses_only_communicator_lifecycle_and_mpi_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, source in [('mpi.h', PROBE_MPI), ('adaptor.h', PROBE_ADAPTOR),
                                  ('global_comm.h', PROBE_COMM), ('api.cpp', PROBE_API)]:
                (root/name).write_text(source)
            binary = root/'probe'
            built = subprocess.run(['c++', '-std=c++17', '-Wall', '-Wextra', '-Werror',
                '-I', str(root), '-I', str(ROOT/'flagcx/include'),
                str(ROOT/'test/perf/host_api/unirunner_perf_native_graph.cpp'),
                str(root/'api.cpp'), '-o', str(binary)], capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            for rank in range(8):
                result = subprocess.run([str(binary)], env=dict(os.environ, TEST_RANK=str(rank)),
                    capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                value = json.loads(result.stdout.split('FLAGCX_NATIVE_GRAPH_INIT ')[1])
                self.assertEqual(value['rank'], rank)
                self.assertEqual(value['pci'], f'0000:{rank:02x}:00.0')
                self.assertIs(value['native'], True)
            for extra in ({'BAD_MODE': '1'}, {'BAD_COUNT': '1'}):
                result = subprocess.run([str(binary)], env=dict(os.environ, TEST_RANK='0', **extra),
                    capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn('FLAGCX_NATIVE_GRAPH_INIT ', result.stdout)


if __name__ == '__main__':
    unittest.main()
