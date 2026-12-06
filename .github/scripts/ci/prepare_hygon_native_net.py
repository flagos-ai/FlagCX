#!/usr/bin/env python3
"""Locate a loadable vendor SHCA RCCL plugin; never replace it with another provider."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOTS = ('/opt/shca', '/opt/hyhal', '/opt/dtk', '/usr/local/lib', '/usr/lib')
CHECK = '''import ctypes,os,sys
lib=ctypes.CDLL(sys.argv[1], mode=os.RTLD_NOW|os.RTLD_LOCAL)
assert any(hasattr(lib,prefix+str(version)) for prefix in ('ncclNetPlugin_v','rcclNetPlugin_v') for version in range(4,11)), 'Missing vendor net plugin ABI'
if len(sys.argv)>2:
 assert any(hasattr(lib,prefix+'8') for prefix in ('ncclNetPlugin_v','rcclNetPlugin_v')), 'Native rail adapter requires vendor NET v8 ABI'
'''


def prepare(output, roots=ROOTS, environ=None, invoke=subprocess.run, require_v8=False):
    env = dict(os.environ if environ is None else environ)
    explicit = env.get('FLAGCX_CI_SHCA_PLUGIN_PATH')
    candidates = [Path(explicit)] if explicit else []
    if not explicit:
        for root in roots:
            directory = Path(root)
            if directory.is_dir():
                candidates.extend(sorted(directory.rglob('librccl-net-shca.so*')))
    attempts = []
    for candidate in dict.fromkeys(p.resolve() for p in candidates if p.is_file()):
        child = dict(env)
        child['LD_LIBRARY_PATH'] = str(candidate.parent) + ':' + env.get('LD_LIBRARY_PATH', '')
        try:
            command = [sys.executable, '-c', CHECK, str(candidate)] + (['--require-v8'] if require_v8 else [])
            checked = invoke(command, env=child,
                             capture_output=True, text=True, timeout=10)
            attempts.append(dict(path=str(candidate), exit_code=checked.returncode,
                                 detail=checked.stdout + checked.stderr))
            if checked.returncode:
                continue
            # RCCL's loader requests this unversioned soname for plugin=shca.
            soname = candidate.parent / 'librccl-net-shca.so'
            if not soname.is_file():
                attempts[-1]['detail'] += '\nMissing unversioned librccl-net-shca.so soname'
                continue
            output.with_suffix('.json').write_text(json.dumps(dict(status='PASS', plugin=str(soname),
                                                                   attempts=attempts), indent=2)+'\n')
            output.write_text('LD_LIBRARY_PATH='+child['LD_LIBRARY_PATH']+'\nNCCL_NET_PLUGIN=shca\n')
            return
        except (OSError, subprocess.TimeoutExpired) as error:
            attempts.append(dict(path=str(candidate), detail=str(error)))
    output.with_suffix('.json').write_text(json.dumps(dict(status='FAIL', attempts=attempts), indent=2)+'\n')
    raise ValueError('No loadable librccl-net-shca.so vendor plugin found. The CI image must supply the '
                     'SHCA RCCL network plugin and dependencies; see native-net-plugin.json. '
                     'FLAGCX_CI_SHCA_PLUGIN_PATH may specify its installed path.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.output)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
