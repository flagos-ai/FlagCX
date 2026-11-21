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


def definition(source, name):
    match = re.search(r'\b' + name + r'\s*\([^;{}]*\)\s*\{', source)
    if not match:
        raise ValueError(f'missing definition: {name}')
    end, depth = match.end(), 1
    while depth:
        depth += (source[end] == '{') - (source[end] == '}')
        end += 1
    return source[match.start():end]


def check_ascend(root, temporary, reference, args, sanitizer):
    """Exercise native POD launchers and bodies with the measured one-core grid."""
    source = (root / 'test/kernel/ascend/device_ir.asc').read_text()
    variants = ['SignalStandalone', 'PutSignalWait', 'PutRSig',
                'PutCounter', 'PutValueRSig', 'SignalShadowFlush']
    names = {f'kernelDev{variant}{team}WorldS'
             for team in ['Intra', 'Inter'] for variant in variants}
    bodies = list(reference)
    for name in names:
        bodies = [re.sub(r'\b' + name + r'\b', 'cuda_' + name, body)
                  for body in bodies]
    bodies += ['#define FLAGCX_IR_SET_FFTS(x) ((void)(x))',
               '#define FLAGCX_IR_HOST_FFTS() 0ULL',
               '#define FLAGCX_IR_BARRIER_ALL() ((void)0)',
               '#define FLAGCX_SIMT_WIDTH 1',
               'constexpr int CT=FLAGCX_COOP_THREAD, CW=FLAGCX_COOP_WARP, '
               'CB=FLAGCX_COOP_BLOCK, TI=FLAGCX_TEAM_INTRA, '
               'TN=FLAGCX_TEAM_INTER, TW=FLAGCX_TEAM_WORLD, '
               'OAR=flagcxDeviceMemoryOrderAcqRel, '
               'OACQ=flagcxDeviceMemoryOrderAcquire, '
               'OREL=flagcxDeviceMemoryOrderRelease, '
               'ORD=flagcxDeviceMemoryOrderRelaxed, SCO=0;']
    for name in ['FlagcxAscendIrSignalArgs', 'FlagcxAscendIrPutSignalArgs',
                 'FlagcxAscendIrPutValueRSigArgs']:
        bodies.append(re.search(r'struct ' + name + r'\s*\{[^}]+\};', source)[0])
    bodies.append('bool ' + definition(source, 'flagcxAscendIrTestCoopActive'))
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
    prefix = harness[:harness.index('int main() {')].replace('ctas = 4', 'ctas = 1')
    unified = harness[harness.index('  int verdict[ranks][ctas];'):]
    unified = unified.replace('for (bool klx : {false, true})',
                              'for (bool klx : {false})')
    unified = unified[:unified.index('  std::puts(')] + (
        '  std::puts("actual Ascend S20-S25 POD launchers/kernels: PASS '
        '(single AI core, variant rounds, six groups, tails/guards)");\n}\n')
    model = temporary / 'ascend_signal_kernel_sim.cpp'
    model.write_text(prefix + 'int main() {\n  flagcxDevComm dc;\n'
                     '  flagcxDevMem send{sendData}, recv{recvData};\n'
                     '  const void *comm=&dc, *src=&send, *dst=&recv;\n' + unified)
    binary = temporary / 'ascend_signal_kernel_sim'
    subprocess.run([args.cxx, '-std=c++14', '-pthread', '-O1', *sanitizer,
                    '-DUSE_ASCEND_ADAPTOR', '-I' + str(temporary),
                    '-I' + str(root / 'test/kernel/include'),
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
    reference = None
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
            reference = bodies
    irnames = ['kernelNetResetS', 'kernelNetPutSignalIncS',
               'kernelNetPutSignalAddS', 'kernelNetCounterPipelineS',
               'kernelNetFlushDecoupleS', 'kernelNetPutValueS', 'kernelNetSignalS',
               'kernelNetWaitSignalFlushS', 'kernelNetOneSidedAlltoAllS']
    irnames += [f'kernelDev{variant}{team}WorldS'
                for team in ['Intra', 'Inter']
                for variant in ['SignalStandalone', 'PutSignalWait', 'PutRSig',
                                'PutCounter', 'PutValueRSig', 'SignalShadowFlush']]
    # Compile the changed launcher calls as ordinary host calls as well: an
    # omitted round argument must fail here even without a device compiler.
    irnames += [f'launchKernelDev{variant}{team}WorldS'
                for team in ['Intra', 'Inter']
                for variant in ['PutSignalWait', 'PutRSig', 'PutCounter']]
    ir_reference = None
    for platform, extension in [('nvidia', 'cu'), ('du', 'hip'),
                                 ('ppu', 'cu'), ('iluvatar', 'cu'),
                                 ('musa', 'mu'), ('maca', 'cu')]:
        source = (root / f'test/kernel/{platform}/device_ir.{extension}').read_text()
        bodies = ['void ' + definition(source, name) for name in irnames]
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
        normalized = [normalize(body) for body in bodies]
        if ir_reference is not None and normalized != ir_reference:
            raise ValueError(f'{platform}: scalar/unified protocol differs from NVIDIA')
        ir_reference = normalized
        if platform == 'nvidia':
            ir_bodies = [re.sub(r'<<<.*?>>>', '', body, flags=re.S)
                         for body in bodies]
    reference += ir_bodies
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
        (temporary / 'signal_test_kernels.inc').write_text('\n\n'.join(reference))
        binary = temporary / 'signal_kernel_sim'
        sanitizer = ['-fsanitize=address,undefined', '-fno-omit-frame-pointer'] if args.sanitize else []
        subprocess.run([args.cxx, '-std=c++14', '-pthread', '-O1', *sanitizer,
                        '-I' + str(temporary),
                        '-I' + str(root / 'test/kernel/include'),
                        str(Path(__file__).with_name('signal_kernel_sim.cpp')),
                        '-o', str(binary)], check=True)
        subprocess.run([str(binary)], check=True, timeout=60)
        check_ascend(root, temporary, reference, args, sanitizer)


if __name__ == '__main__':
    main()
