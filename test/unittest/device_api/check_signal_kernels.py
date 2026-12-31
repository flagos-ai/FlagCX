#!/usr/bin/env python3
"""Compile/run the actual legacy, scalar and unified kernel bodies against a host protocol model.

The model checks ownership, thresholds and independent rank-barrier channels;
it is not a replacement for device compilation or GPU/NIC validation.
"""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile


def definitions(source, name):
    bodies = []
    for match in re.finditer(r'\b' + name + r'\s*\([^;{}]*\)\s*\{', source):
        end, depth = match.end(), 1
        while depth:
            depth += (source[end] == '{') - (source[end] == '}')
            end += 1
        bodies.append(source[match.start():end])
    if not bodies:
        raise ValueError(f'missing definition: {name}')
    return bodies


def definition(source, name):
    return definitions(source, name)[0]


def check_iluvatar_bridges(root, cxx, temporary, sanitizer):
    """Compile both overloads and execute the real bridge/launcher forwarding."""
    source = (root / 'test/kernel/iluvatar/device_ir.cu').read_text()
    bodies, calls = [], []
    names = [f'launchKernelDev{variant}{team}WorldS'
             for team in ['Intra', 'Inter']
             for variant in ['PutSignalWait', 'PutRSig', 'PutCounter']]
    for index, name in enumerate(names):
        overloads = definitions(source, name)
        if len(overloads) != 2:
            raise ValueError(f'{name}: expected AS1 launcher and host bridge')
        launcher, bridge = overloads
        kernel = name.replace('launchKernel', 'kernel', 1)
        signature = definition(source, kernel).split('{', 1)[0]
        bodies.append('void ' + signature + '{\n'
                      f'  target = {index};\n'
                      '  round = selectedVariant; length = bytes;\n'
                      '  delay = skew; output = result;\n}')
        # Replace the SDK launch with a recorder call; retain the real AS1
        # parameter types, generic overload and explicit address-space casts.
        bodies.append('void ' + re.sub(r'<<<.*?>>>', '', launcher, flags=re.S))
        bodies.append('void ' + bridge)
        variants = 3 if 'PutCounter' in name else 2
        calls.append(f'  Bridge bridge{index} = static_cast<Bridge>(&{name});\n'
                     f'  for (int v = 0; v < {variants}; ++v) {{\n'
                     '    target = round = -1;\n'
                     f'    bridge{index}(nullptr, nullptr, nullptr, &result,\n'
                     f'                   {1024 + index}, nullptr, {17 + index}, v);\n'
                     f'    assert(target == {index} && round == v);\n'
                     f'    assert(length == {1024 + index} && delay == {17 + index});\n'
                     '    assert(output == &result);\n  }')
    code = ('#include <cassert>\n#include <cstddef>\n'
            'using flagcxStream_t = void *;\n'
            'int target, round; size_t length; unsigned delay; int *output;\n' +
            '\n\n'.join(bodies) + '\nint main() {\n  int result = 0;\n'
            '  using Bridge = void (*)(const void *, const void *, const void *,\n'
            '                          int *, size_t, flagcxStream_t, unsigned, int);\n' +
            '\n'.join(calls) + '\n}\n')
    compiler = subprocess.run([cxx, '--version'], capture_output=True,
                              text=True, check=True).stdout
    if 'clang' in compiler.lower():
        code = '#define FLAGCX_IR_GLOBAL_PTR __attribute__((address_space(1)))\n' + code
    else:
        # GCC ignores address_space attributes. Preserve overload separation
        # with an explicitly constructed pointer model instead of erasing AS1.
        code = re.sub(r'const\s+void\s+FLAGCX_IR_GLOBAL_PTR\s*\*', 'As1Pointer ', code)
        code = ('struct As1Pointer { explicit As1Pointer(const void *) {} };\n' + code)
    probe = temporary / 'iluvatar_bridges.cpp'
    binary = temporary / 'iluvatar_bridges'
    probe.write_text(code)
    subprocess.run([cxx, '-std=c++14', '-O1', *sanitizer, str(probe),
                    '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=10)
    print('actual Iluvatar bridges: PASS (six overload pairs, all variants)', flush=True)


def check_enflame_inter_launchers(root, cxx, temporary, sanitizer):
    """Check main's real inter launchers against their dedicated host callers."""
    declarations, launchers, calls = [], [], []
    cases = [('device_api', 'launchKernelNetWaitSignalFlush', 'flagcxResult_t'),
             ('device_ir', 'launchKernelNetWaitSignalFlushS', 'void'),
             ('device_ir', 'launchKernelNetCounterPipelineS', 'void')]
    for index, (unit, name, result) in enumerate(cases):
        header = (root / f'test/kernel/include/{unit}.h').read_text()
        declarations.append(re.search(
            r'\b' + result + r'\s+' + name + r'\s*\([^;{}]*\);', header)[0])
        source = (root / f'test/kernel/enflame/{unit}.tops').read_text()
        launchers.append(result + ' ' + definition(source, name))
        host = (root / f'test/unittest/device_api/enflame/test_{unit}_inter.cpp').read_text()
        match = re.search(r'\b' + name + r'\s*\(', host)
        end, depth = match.end(), 1
        while depth:
            depth += (host[end] == '(') - (host[end] == ')')
            end += 1
        call = host[match.start():end]
        calls.append((f'  assert({call} == flagcxSuccess);' if result != 'void'
                      else f'  {call};') + f'\n  assert(target == {index});')
    code = r'''
#include <cassert>
#include <cstddef>
#include <cstdint>
#define FLAGCX_IR_GLOBAL_PTR
#define ECCL_INTER_GRID_DIM 1
#define ECCL_INTER_BLOCK_DIM 1
#define ECCL_INTER_THREAD_DIM 8
using flagcxResult_t = int;
using flagcxStream_t = void *;
constexpr int flagcxSuccess = 0, flagcxInternalError = 1;
struct flagcxDevComm { int rank; };
using flagcxDevComm_t = flagcxDevComm *;
int target = -1, launches = 0;
void flagcxInterTestWaitSignalFlushKernel(flagcxDevComm dc) {
  assert(dc.rank == 7); target = 0;
}
void kernelNetWaitSignalFlushS(const void *dc, uint64_t *results, unsigned skew) {
  assert(static_cast<const flagcxDevComm *>(dc)->rank == 7); target = 1;
}
void kernelNetCounterPipelineS(const void *dc, const void *src,
                               const void *dst, size_t count,
                               uint64_t *results, unsigned skew) {
  assert(static_cast<const flagcxDevComm *>(dc)->rank == 7);
  assert(src != dst && src && dst && count == 19); target = 2;
}
template <int Grid, int Blocks, int Threads, class Kernel, class... Args>
flagcxResult_t launchKernelExC(Kernel kernel, flagcxStream_t stream, Args... args) {
  static_assert(Grid == 1 && Blocks == 1 && Threads == 8, "retain native launch");
  assert(stream); ++launches; kernel(args...); return flagcxSuccess;
}
'''
    code += '\n'.join(declarations + launchers) + r'''
int main() {
  flagcxDevComm dc{7}; flagcxDevComm_t devComm = &dc;
  flagcxStream_t stream = &target;
  const void *devCommPtr = &dc, *sendMemPtr = &target, *recvMemPtr = &launches;
  size_t countPerPeer = 19;
''' + '\n'.join(calls) + '\n  assert(launches == 3);\n}\n'
    probe = temporary / 'enflame_inter_launchers.cpp'
    binary = temporary / 'enflame_inter_launchers'
    probe.write_text(code)
    subprocess.run([cxx, '-std=c++11', '-O1', *sanitizer, str(probe),
                    '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=10)
    print('actual Enflame inter launchers: PASS '
          '(public ABI, dedicated host calls, native 1x1x8 launch)', flush=True)


def check_ascend(root, temporary, reference, args, sanitizer):
    """Exercise native POD launchers and bodies on the four-block grid."""
    source = (root / 'test/kernel/ascend/device_ir.asc').read_text()
    # Both arguments are ints, so the fake macro below cannot tell them apart:
    # pin the call shape that keeps blocks sharing a context on their own
    # barrier channel (MC952 review P1).
    drain_calls = re.findall(r'FLAGCX_IR_DRAIN_BARRIER\(([^)]*)\);', source)
    if not drain_calls or any(call.strip() != 'b, contextId'
                              for call in drain_calls):
        raise ValueError('Ascend drain barrier must pass the block index as '
                         'its channel: FLAGCX_IR_DRAIN_BARRIER(b, contextId)')
    variants = ['SignalStandalone', 'PutSignalWait', 'PutRSig',
                'PutCounter', 'PutValueRSig', 'SignalShadowFlush']
    names = {f'kernelDev{variant}{team}WorldS'
             for team in ['Intra', 'Inter'] for variant in variants}
    bodies = ["constexpr int expectedS23Count = 1;"] + list(reference)
    for name in names:
        bodies = [re.sub(r'\b' + name + r'\b', 'cuda_' + name, body)
                  for body in bodies]
    bodies += ['#define FLAGCX_IR_SET_FFTS(x) ((void)(x))',
               '#define FLAGCX_IR_HOST_FFTS() 0ULL',
               '#define FLAGCX_IR_DRAIN_BARRIER(blockId, contextId) '
               '((void)(blockId), (void)(contextId))',
               'static unsigned get_block_idx() { return (unsigned)simCta; }',
               *re.findall(r'^#define (?:OREL|OACQ|OAR|ORD|SCO|TI|TN|TW|CT|CW|CB) .+',
                           source, re.M)]
    for name in ['FlagcxAscendIrSignalArgs', 'FlagcxAscendIrPutSignalArgs',
                 'FlagcxAscendIrPutValueRSigArgs', 'FlagcxAscendIrPutValueArgs']:
        bodies.append(re.search(r'struct ' + name + r'\s*\{[^}]+\};', source)[0])
    bodies.append(re.search(r'constexpr int kAscendBarrierSlotInts = \d+;',
                            source)[0])
    bodies.append(re.search(r'struct FlagcxAscendIrBarrierArgs\s*\{[^}]+\};',
                            source)[0])
    bodies.append('void ' +
                  definition(source, 'flagcxAscendIrGatherBarrierSlotsKernel'))
    bodies.append('void ' + re.sub(
        r'<<<.*?>>>', '', definition(source, 'flagcxAscendIrGatherVerdicts'),
        flags=re.S))
    bodies.append('bool ' + definition(source, 'flagcxAscendIrTestCoopActive'))
    # S18B uses native 128-byte offsets. Extract both actual bodies/launchers
    # so the capacity regression also checks their writes against the buffer.
    for team in ['Intra', 'Inter']:
        kernel = f'flagcxAscendDevPutValue{"Inter" if team == "Inter" else ""}Kernel'
        bodies.append('void ' + definition(source, kernel))
        launcher = f'launchKernelDevPutValue{team}WorldS'
        body = re.sub(r'<<<.*?>>>', '', definition(source, launcher), flags=re.S)
        bodies.append('namespace ascendLaunch { void ' + body + ' }')
    for team in ['Intra', 'Inter']:
        for variant in variants:
            kernel = f'flagcxAscendDev{variant}{"Inter" if team == "Inter" else ""}Kernel'
            bodies.append('void ' + definition(source, kernel))
            launcher = f'launchKernelDev{variant}{team}WorldS'
            body = re.sub(r'<<<.*?>>>', '', definition(source, launcher), flags=re.S)
            bodies.append('namespace ascendLaunch { void ' + body + ' }')
            if variant in ['PutSignalWait', 'PutRSig', 'PutCounter']:
                bodies.append('static_assert(std::is_same<decltype(&ascendLaunch::' +
                              launcher + '), decltype(&::' + launcher +
                              ')>::value, "Ascend launcher signature mismatch");')
            # Adapt the shared harness to the real native host launcher so
            # selectedVariant packing and forwarding are tested as well.
            argspec = 'const void *c, '
            callargs = 'c, '
            if variant in ['PutSignalWait', 'PutRSig', 'PutCounter']:
                argspec += 'const void *dst, const void *src, '
                callargs += 'dst, src, '
            elif variant == 'PutValueRSig':
                argspec += 'const void *dst, '
                callargs += 'dst, '
            argspec += 'int *results, '
            callargs += 'results, '
            if variant in ['PutSignalWait', 'PutRSig', 'PutCounter', 'PutValueRSig']:
                argspec += 'size_t bytes, '
                callargs += 'bytes, '
            argspec += 'unsigned skew'
            callargs += 'nullptr, skew'
            if variant in ['PutSignalWait', 'PutRSig', 'PutCounter']:
                argspec += ', int selectedVariant'
                callargs += ', selectedVariant'
            bodies.append(f'void kernelDev{variant}{team}WorldS({argspec}) {{ '
                          f'ascendLaunch::{launcher}({callargs}); }}')
    (temporary / 'signal_test_kernels.inc').write_text('\n\n'.join(bodies))
    harness = Path(__file__).with_name('signal_kernel_sim.cpp').read_text()
    prefix = harness[:harness.index('int main() {')]
    unified = harness[harness.index('  int verdict[ranks][ctas];'):]
    unified = unified.replace(
        'int verdict[ranks][ctas];',
        'int verdict[ranks][ctas * kAscendBarrierSlotInts];')
    unified = unified.replace('verdict[r][b]',
                              'verdict[r][b * kAscendBarrierSlotInts]')
    unified = unified.replace('for (bool klx : {false, true})',
                              'for (bool klx : {false})')
    unified = unified[:unified.index('  std::puts(')] + (
        '  std::puts("actual Ascend S20-S25 POD launchers/kernels: PASS '
        '(four-block grid, per-block verdict slots, variant rounds, six '
        'groups, tails/guards)");\n}\n')
    model = temporary / 'ascend_signal_kernel_sim.cpp'
    s18 = r'''
  // Use the production capacity helper and actual native S18B launchers.
  // The transport checks each 8-byte write; guards cover the host clear/copy.
  for (bool inter : {false, true})
    for (size_t requested : {size_t(1), size_t(16), size_t(64), size_t(128)}) {
      size_t capacity = deviceApiUnifiedBufferSize(requested, ranks, inter ? 9 : 6,
                                                     kFlagcxTestPayloadGroups, kFlagcxTestUnifiedCtas);
      constexpr size_t guardWords = 8;
      assert(capacity >= kFlagcxTestS18PutValueBytes);
      assert(guardWords * sizeof(float) + capacity <= sizeof(recvData[0]));
      flagcxDevMem boundedDst{recvData, guardWords, capacity / sizeof(float)};
      int verdict[ranks][ctas * kAscendBarrierSlotInts] = {};
      for (int r = 0; r < ranks; ++r) {
        for (auto &word : recvData[r]) word = -919;
        std::memset(recvData[r] + guardWords, 0xAA, kFlagcxTestS18PutValueBytes);
      }
      stage = "Ascend S18B strided capacity";
      run([&] {
        if (inter)
          ascendLaunch::launchKernelDevPutValueInterWorldS(
              comm, &boundedDst, verdict[simRank], requested, nullptr);
        else
          ascendLaunch::launchKernelDevPutValueIntraWorldS(
              comm, &boundedDst, verdict[simRank], requested, nullptr);
      });
      for (int r = 0; r < ranks; ++r) {
        for (int b = 0; b < ctas; ++b)
          assert(verdict[r][b * kAscendBarrierSlotInts] == 1);
        unsigned char readback[kFlagcxTestS18PutValueBytes];
        std::memcpy(readback, recvData[r] + guardWords, sizeof(readback));
        for (int combo = 0; combo < 6; ++combo) {
          int previous = combo % 2 ? (r + ranks - 1) % ranks
                         : inter ? ((r / 2 + ranks / 2 - 1) % (ranks / 2)) * 2 + r % 2
                                 : r - r % 2 + (r % 2 + 1) % 2;
          size_t off = combo * kFlagcxTestS18PutValueStrideBytes;
          uint64_t value;
          std::memcpy(&value, readback + off, sizeof(value));
          assert(value == uint64_t(previous * 100 + combo));
          for (size_t i = sizeof(value); i < kFlagcxTestS18PutValueStrideBytes; ++i)
            assert(readback[off + i] == 0xAA);
        }
        for (int i = 0; i < rowWords; ++i)
          if (size_t(i) < guardWords ||
              size_t(i) >= guardWords + capacity / sizeof(float))
            assert(recvData[r][i] == -919);
      }
    }
  std::puts("actual Ascend S18B POD launchers/kernels: PASS "
            "(INTRA/INTER/WORLD, 1/16/64/128 bytes, strided slots/guards)");
'''
    model.write_text(prefix + 'int main() {\n  flagcxDevComm dc;\n'
                     '  flagcxDevMem send{sendData}, recv{recvData};\n'
                     '  const void *comm=&dc, *src=&send, *dst=&recv;\n' + s18 + unified)
    binary = temporary / 'ascend_signal_kernel_sim'
    subprocess.run([args.cxx, '-std=c++14', '-pthread', '-O1', *sanitizer,
                    '-DUSE_ASCEND_ADAPTOR', '-DFLAGCX_ASCEND_PUTVALUE_LINE_STRIDE',
                    '-DFLAGCX_TEST_ALLOCATOR_SHMEM', '-I' + str(root / 'flagcx/include'),
                    '-I' + str(temporary),
                    '-I' + str(root / 'test/kernel/include'),
                    '-I' + str(root / 'flagcx/adaptor/include'),
                    '-I' + str(Path(__file__).parent), str(model),
                    '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cxx', default='c++')
    parser.add_argument('--sanitize', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    names = ['ipcAlltoAll', 'flagcxInterTestResetKernel',
             'flagcxInterTestPutSignalIncKernel',
             'flagcxInterTestPutSignalAddDecoupledKernel',
             'flagcxInterTestMultiContextPutReleaseKernel',
             'flagcxInterTestCounterPipelineKernel',
             'flagcxInterTestFlushDecoupleKernel', 'flagcxInterTestPutValueKernel',
             'flagcxInterTestSignalKernel', 'flagcxInterTestWaitSignalFlushKernel',
             'flagcxInterOneSidedAlltoAllKernel']
    legacy = None
    normalized_reference = None
    for platform, extension in [('nvidia', 'cu'), ('du', 'hip'),
                                 ('ppu', 'cu'), ('iluvatar', 'cu'),
                                 ('musa', 'mu'), ('maca', 'cu')]:
        source = (root / f'test/kernel/{platform}/device_api.{extension}').read_text()
        bodies = ['void ' + definition(source, name) for name in names]
        normalized = [re.sub(r'\s+', '', re.sub(r'//[^\n]*', '', body)) for body in bodies]
        if normalized_reference is not None and normalized != normalized_reference:
            raise ValueError(f'{platform}: legacy protocol differs from NVIDIA')
        normalized_reference = normalized
        if platform == 'nvidia':
            legacy = bodies
    irnames = ['kernelNetResetS', 'kernelNetPutSignalIncS',
               'kernelNetPutSignalAddS', 'kernelNetCounterPipelineS',
               'kernelNetFlushDecoupleS', 'kernelNetPutValueS', 'kernelNetSignalS',
               'kernelNetWaitSignalFlushS', 'kernelNetOneSidedAlltoAllS']
    put_variants = ['PutSignalWait', 'PutRSig', 'PutCounter', 'PutValueRSig']
    irnames += [f'kernelDev{variant}{team}WorldS'
                for team in ['Intra', 'Inter']
                for variant in ['SignalStandalone', *put_variants, 'SignalShadowFlush']]
    # Compile the changed launcher calls as ordinary host calls as well: an
    # omitted round argument must fail here even without a device compiler.
    irnames += [f'launchKernelDev{variant}{team}WorldS'
                for team in ['Intra', 'Inter']
                for variant in ['PutSignalWait', 'PutRSig', 'PutCounter']]
    # Compare S21-S24 kernels within each implementation (loop or macro).
    # Only HIP loops over S5, S20 and S25. Compare its per-lane protocol with
    # the expanded NVIDIA kernels in addition to the concurrent rank model.
    shadow_kernels = [f'kernelDevSignalShadowFlush{team}WorldS'
                      for team in ['Intra', 'Inter']]
    signal_kernels = [f'kernelDevSignalStandalone{team}WorldS'
                      for team in ['Intra', 'Inter']] + shadow_kernels
    pipeline = 'kernelNetCounterPipelineS'
    signal_kernels.append(pipeline)
    signal_sources = []
    loop_platforms = ('nvidia', 'ppu', 'du', 'maca')
    loop_kernels = {f'kernelDev{variant}{team}WorldS'
                    for team in ['Intra', 'Inter'] for variant in put_variants}
    # The loop kernels delegate the protocol to these helpers. Compare the
    # same definitions we compile, in dependency order.
    slot_helpers = [('flagcxDevCoopKind_t', 'unifiedPutCoop'),
                    ('int', 'unifiedPutPeer')]
    loop_helpers = slot_helpers + [('void', 'run' + variant) for variant in put_variants]
    ir_functions = [('void', name) for name in irnames]
    ir_reference = {}
    ir_models = {}
    for platform, extension in [('nvidia', 'cu'), ('du', 'hip'),
                                 ('ppu', 'cu'), ('iluvatar', 'cu'),
                                 ('musa', 'mu'), ('maca', 'cu')]:
        source = (root / f'test/kernel/{platform}/device_ir.{extension}').read_text()
        if platform in ('du', 'maca'):
            source = source.replace('#include "device_ir_put.cuh"',
                                    (root / 'test/kernel/include/device_ir_put.cuh').read_text())
        # A flush by an early CTA cannot cover a late CTA's future requests.
        for team in ['Intra', 'Inter']:
            for variant in ['Put', 'PutValue', 'Get']:
                body = definition(source, f'kernelDev{variant}{team}WorldS')
                if 'myBlockIdx < nContexts' in body:
                    raise ValueError(f'{platform}: shared-context producer skips flush')

        # Ignore historical blank-line/comment differences between platforms.
        def normalize(body):
            text = re.sub(r'\s+', '', re.sub(r'//[^\n]*', '', body)).replace('\\', '')
            # PPU materializes macro arguments to work around its compiler.
            text = text.replace('constintsignalMode=(int)(signalVariant);', '')
            return text.replace('signalMode', '(signalVariant)')
        uses_loops = platform in loop_platforms
        helpers = loop_helpers if uses_loops else []
        if platform == 'du':
            helpers = helpers + [('void', 'runSignalStandalone')]
        bodies = {}
        for result, name in helpers + ir_functions:
            body = result + ' ' + definition(source, name)
            bodies[name] = body
            if platform == 'du' and name in signal_kernels:
                continue  # Compared against NVIDIA by signal_standalone_sim.
            key = (name, uses_loops and name in loop_kernels)
            normalized = normalize(body)
            if ir_reference.setdefault(key, normalized) != normalized:
                raise ValueError(f'{platform}: protocol differs for {name}')
        if platform in ('nvidia', 'du'):
            signal_sources.append(f'namespace {platform} {{')
            signal_sources.append('bool ' + definition(source, 'flagcxUnifiedIrTestCoopActive'))
            if platform == 'du':
                for name in (pipeline, 'runSignalStandalone', *shadow_kernels):
                    if not re.search(r'#pragma\s+unroll\s+1\s+for\s*\(', bodies[name]):
                        raise ValueError(f'du: {name} must limit loop unrolling')
                signal_sources.extend(bodies[name] for _, name in slot_helpers)
                signal_sources.append(bodies['runSignalStandalone'])
            signal_sources.extend(bodies[name] for name in signal_kernels)
            signal_sources.append('}')
        if uses_loops or platform == 'musa':
            ir_models[platform] = [
                re.sub(r'<<<.*?>>>', '', body, flags=re.S) for body in bodies.values()]
    reference = []
    source = (root / 'test/kernel/klx/device_ir.xpu').read_text()
    for result, name in [('bool', 'irCoopActive'),
                         ('bool', 'irPutCoopSupported'),
                         ('IrPrimaryTeam', 'irPrimaryTeam')]:
        reference.append(result + ' ' + definition(source, name))
    reference += ['void ' + definition(source, f'kernelDev{variant}UnifiedS')
                  for variant in ['PutSignalWait', 'PutRSig', 'PutCounter']]
    # The other platform launchers must forward the round argument and retain
    # the same public test signature, including unsupported GIN stubs.
    reference.append('#include <type_traits>')
    for platform, extension in [('klx', 'xpu'), ('enflame', 'tops')]:
        source = (root / f'test/kernel/{platform}/device_ir.{extension}').read_text()
        reference.append(f'namespace {platform}Launch {{')
        if platform == 'klx':
            reference.append('using XPUStream = void *;\n'
                             'void irWait(XPUStream, const char *) {}')
        elif platform == 'enflame':
            reference.append(
                'template <int Grid, int Blocks, int Threads, class Kernel, class... Args>\n'
                'void launchKernelExC(Kernel kernel, flagcxStream_t, Args... args) {\n'
                '  kernel(args...);\n'
                '}')
        for team in ['Intra', 'Inter']:
            for variant in ['PutSignalWait', 'PutRSig', 'PutCounter']:
                name = f'launchKernelDev{variant}{team}WorldS'
                body = re.sub(r'<<<.*?>>>', '', definition(source, name), flags=re.S)
                reference.append('void ' + body)
                reference.append('static_assert(std::is_same<decltype(&' + name +
                                 '), decltype(&::' + name + ')>::value, '
                                 '"platform launcher signature mismatch");')
        reference.append('}')
    with tempfile.TemporaryDirectory(prefix='flagcx-signal-') as directory:
        temporary = Path(directory)
        binary = temporary / 'signal_kernel_sim'
        sanitizer = ['-fsanitize=address,undefined', '-fno-omit-frame-pointer'] if args.sanitize else []
        check_iluvatar_bridges(root, args.cxx, temporary, sanitizer)
        check_enflame_inter_launchers(root, args.cxx, temporary, sanitizer)

        def run_model(filename):
            subprocess.run([args.cxx, '-std=c++14', '-pthread', '-O1', *sanitizer,
                            '-I' + str(temporary),
                            '-I' + str(root / 'test/kernel/include'),
                            '-I' + str(root / 'flagcx/adaptor/include'),
                            str(Path(__file__).with_name(filename)),
                            '-o', str(binary)], check=True)
            subprocess.run([str(binary)], check=True, timeout=60)

        (temporary / 'standalone_kernels.inc').write_text('\n\n'.join(signal_sources))
        run_model('signal_standalone_sim.cpp')
        for platform, ir_bodies in ir_models.items():
            print(f'Checking {platform} IR kernels', flush=True)
            count = 3 if platform in loop_platforms else 1
            kernels = [f"constexpr int expectedS23Count = {count};"] + legacy + ir_bodies + reference
            (temporary / 'signal_test_kernels.inc').write_text('\n\n'.join(kernels))
            run_model('signal_kernel_sim.cpp')
        check_ascend(root, temporary, legacy + ir_models['nvidia'] + reference,
                     args, sanitizer)


if __name__ == '__main__':
    main()
